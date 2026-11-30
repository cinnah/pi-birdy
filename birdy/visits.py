"""Visits: one bird's photos within `visits.gap_seconds`, one label, one alert, one correction.

All decisions here are arithmetic on stored embeddings; no model runs. One RLock serialises
assign/merge/resolve/close/correct across the pipeline and web threads."""

from __future__ import annotations

import logging
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from birdy.live import LiveConfig
from birdy.publish import local_day_bounds
from birdy.species import Bank, score_candidates
from birdy.store import Capture, Store, Visit

log = logging.getLogger(__name__)

KEEP_OWN = 0.8            # a photo keeps its own species over the vote at or above this (second bird in frame)
ALERT_AFTER = 300         # seconds a visit may stay open before it alerts with the vote so far
LATE = timedelta(minutes=10)   # a visit whose last photo is older than this at decision time never alerts


@dataclass(frozen=True)
class Vote:
    species: str
    p: float


@dataclass(frozen=True)
class Change:
    capture_id: int
    old_species: str | None
    new_species: str | None
    captured_at: datetime


@dataclass(frozen=True)
class _Candidates:
    """The current candidate names as the bank holds them, kept until the list or `[species]` changes."""

    rows: np.ndarray                 # bank rows
    emb: np.ndarray                  # their name embeddings [C, D]
    names: list[str]                 # the name a capture's species is stored under, per candidate
    where: dict[str, np.ndarray]     # name -> its positions in `names` (two taxa can share a common name)


def vote(embeddings: list[np.ndarray], bank: Bank, cand_rows: np.ndarray, threshold: float,
         cand_emb: np.ndarray | None = None) -> Vote | None:
    """Pooled (mean, renormalised) embedding scored over the candidates; None below `threshold`."""
    if not embeddings:
        return None
    pooled = np.mean(np.stack(embeddings), axis=0)
    n = float(np.linalg.norm(pooled))
    if n == 0.0:
        return None
    pooled = pooled / n
    scored = score_candidates(bank, cand_rows, pooled, cand_emb)
    if not scored or scored[0][1] < threshold:
        return None
    row, p = scored[0]
    return Vote(bank.common[row] or bank.latin[row], p)


def final_label(*, manual_is_bird: bool | None, manual_species: str | None, own: tuple[str, float] | None,
                vote_species: str | None) -> tuple[bool, str | None]:
    """(is_bird, species) for one photo. Priority: correction > keep-own > vote > unnamed."""
    if manual_is_bird is False:
        return False, None
    if manual_is_bird is True:
        return True, manual_species
    if own is not None and own[1] >= KEEP_OWN and own[0] != vote_species:
        return True, own[0]
    return True, vote_species


class Visits:
    def __init__(self, store: Store, live: LiveConfig, bank: Bank | None, species_list, notifier=None, publisher=None) -> None:
        self._store, self._live, self._bank, self._list = store, live, bank, species_list
        self._notifier, self._publisher = notifier, publisher
        self._lock = threading.RLock()
        self._cand: _Candidates | None = None
        self._cand_key = None

    @property
    def species_list(self):
        """The local species list the candidates come from (None = whole bank)."""
        return self._list

    # --- candidates ---------------------------------------------------------
    def _name_of_row(self, row: int) -> str:
        return self._bank.common[row] or self._bank.latin[row]

    def _candidates(self) -> _Candidates:
        """Rebuilt only when the species list's version or the `[species]` config changed (the
        classifier's rule, `_refresh_candidates`): a resolve must not walk the 11k-name bank."""
        cfg = self._live.get().species
        # version is read before candidates(): a reload in between gives one redundant rebuild, never a stale set
        key = (getattr(self._list, "version", None), cfg)
        if self._cand is None or key != self._cand_key:
            if self._bank is None:
                rows = np.array([], np.int64)
                emb = np.zeros((0, 0), np.float32)
            else:
                rows = self._bank.rows_for(self._list.candidates(cfg) if self._list is not None else None)
                emb = self._bank.rows_emb(rows)
            names = [self._name_of_row(r) for r in rows.tolist()]
            where: dict[str, list[int]] = {}
            for i, n in enumerate(names):
                where.setdefault(n, []).append(i)
            self._cand = _Candidates(rows, emb, names, {n: np.array(ix) for n, ix in where.items()})
            self._cand_key = key
        return self._cand

    @staticmethod
    def _score_all(embs: dict[int, np.ndarray], cand: _Candidates, scale: float) -> dict[int, np.ndarray]:
        """Every photo's own softmax over the candidates in one matmul: {capture id: p per candidate}."""
        if len(cand.rows) == 0 or not embs:
            return {}
        ids = list(embs)
        logits = scale * (cand.emb @ np.stack([embs[i] for i in ids]).T)   # [C, M]
        p = np.exp(logits - logits.max(axis=0, keepdims=True))
        p /= p.sum(axis=0, keepdims=True)
        return {cid: p[:, j] for j, cid in enumerate(ids)}

    # --- entry points ----------------------------------------------------------
    def photo_classified(self, c: Capture, live: bool) -> list[Change]:
        """After `store_verdict`: a bird joins/creates a visit and the visit is resolved; a non-bird
        is resolved alone (final = model, no species)."""
        with self._lock:
            c = self._store.get(c.id)       # the caller's copy may be stale by the time we hold the lock
            if c is None:
                return []
            if not self._is_member(c):
                if c.visit_id is None:
                    return self.resolve_single(c.id)
                return self.resolve(c.visit_id)
            vid = c.visit_id if c.visit_id is not None else self.assign(c, live=live)
            return self.resolve(vid)

    def _is_member(self, c: Capture) -> bool:
        """A person's word, else the model's verdict; never the final is_bird column (written here)."""
        if c.manual_is_bird is not None:
            return bool(c.manual_is_bird)
        return bool(c.model_is_bird)

    def assign(self, c: Capture, live: bool) -> int:
        """Put a bird photo in a visit: a new one, the one within `gap`, or several merged into the lowest id."""
        with self._lock:
            gap = timedelta(seconds=self._live.get().visits.gap_seconds)
            found = [v for v in self._store.visits_overlapping(c.captured_at - gap, c.captured_at + gap)
                     if self._store.bird_members(v.id)]
            if not found:
                vid = self._store.create_visit(c.captured_at, c.captured_at, alert="pending" if live else "skipped")
            else:
                vid = found[0].id
                if len(found) > 1:
                    # merged alert: sent if any was sent, else skipped if any was, else pending
                    states = {v.alert for v in found}
                    alert = "sent" if "sent" in states else "skipped" if "skipped" in states else "pending"
                    self._store.merge_visits(vid, [v.id for v in found[1:]], alert=alert)
            self._store.attach_to_visit(c.id, vid, extend=True)
            # one visit, one correction: the latest one (with its time) goes to every photo that lacks it
            photos = self._store.visit_photos(vid)
            corrected = max((p for p in photos if p.manual_at is not None), key=lambda p: (p.manual_at, p.id), default=None)
            if corrected is not None and any((p.manual_is_bird, p.manual_species, p.manual_at) !=
                                             (corrected.manual_is_bird, corrected.manual_species, corrected.manual_at) for p in photos):
                self._store.set_manual_visit(vid, is_bird=bool(corrected.manual_is_bird), species=corrected.manual_species,
                                             at=corrected.manual_at)
            return vid

    def resolve_single(self, capture_id: int) -> list[Change]:
        """A photo with no visit: final = its correction, else the model's verdict (species only for a bird)."""
        with self._lock:
            c = self._store.get(capture_id)
            if c is None:
                return []
            conf = c.model_confidence or 0.0
            if c.manual_is_bird is not None:
                is_bird = bool(c.manual_is_bird)
                species = c.manual_species if is_bird else None
                sp_conf = conf if species else None
            else:
                is_bird = bool(c.model_is_bird)
                species = c.model_species if is_bird else None
                sp_conf = c.model_species_confidence if species else None
            changes = []
            # final first, publish state second: a re-rank in between sees the new label, so it
            # can't hand `auto` back to a photo that is about to lose it
            self._store.write_final(c.id, is_bird, conf, species, sp_conf)
            sync = False
            if c.species != species:
                changes.append(Change(c.id, c.species, species, c.captured_at))
                if c.published == "auto" and is_bird:      # a non-bird is cleared just below
                    self._store.set_published(c.id, None)
                    sync = True
            sync |= self._unpublish_non_bird(c, is_bird, changes)
            self._publish(changes, sync=sync)
            return changes

    def resolve(self, visit_id: int) -> list[Change]:
        """Vote the visit's species and write every photo's final columns (see `final_label`); the
        visit's result; re-rank publishing for every species change. An empty visit is deleted."""
        with self._lock:
            photos = self._store.visit_photos(visit_id)
            if not photos:
                self._store.delete_visit(visit_id)
                return []
            cfg = self._live.get()
            cand = self._candidates()
            members = [p for p in photos if self._is_member(p)]
            member_ids = {p.id for p in members}
            embs = self._store.embeddings([p.id for p in members])
            v = (vote([embs[p.id] for p in members if p.id in embs], self._bank, cand.rows, cfg.species.threshold, cand.emb)
                 if self._bank is not None else None)
            if v is None and (self._bank is None or not embs):
                v = self._majority(members)
            vote_species, vote_p = (v.species, v.p) if v is not None else (None, None)
            own_p = self._score_all(embs, cand, self._bank.logit_scale) if self._bank is not None else {}
            names = cand.names
            changes: list[Change] = []
            rerank: set[tuple[str, datetime]] = set()   # same name, new confidence: its day's ranking may move
            sync = False
            for p in photos:
                probs = own_p.get(p.id)
                if probs is not None:
                    best = int(np.argmax(probs))
                    own = (names[best], float(probs[best]))
                else:
                    own = (p.model_species, p.model_species_confidence or 0.0) if p.model_species else None
                if p.id not in member_ids and p.manual_is_bird is None:
                    is_bird, species = False, None          # the model says no bird, and no one said otherwise
                else:
                    is_bird, species = final_label(manual_is_bird=p.manual_is_bird, manual_species=p.manual_species,
                                                   own=own, vote_species=vote_species)
                conf = p.model_confidence or 0.0
                if not is_bird or species is None:
                    sp_conf = None
                elif p.manual_is_bird is True:
                    sp_conf = conf
                else:
                    sp_conf = self._p_for(probs, cand.where, species, p)
                # final first, publish state second (see resolve_single)
                if (p.is_bird, p.species) != (is_bird, species) or p.species_confidence != sp_conf or p.confidence != conf:
                    if p.species == species and species is not None and p.species_confidence != sp_conf:
                        rerank.add((species, p.captured_at))
                    self._store.write_final(p.id, is_bird, conf, species, sp_conf)
                if p.species != species:
                    changes.append(Change(p.id, p.species, species, p.captured_at))
                    if p.published == "auto" and is_bird:      # a non-bird is cleared just below
                        self._store.set_published(p.id, None)
                        sync = True
                sync |= self._unpublish_non_bird(p, is_bird, changes)
            self._store.set_visit_result(visit_id, *self._visit_result(photos, vote_species, vote_p))
            self._publish(changes, rerank, sync=sync)
            return changes

    def _visit_result(self, photos: list[Capture], vote_species: str | None, vote_p: float | None) -> tuple[str | None, float | None]:
        """The visit's (species, p): a person's correction wins over the vote. A corrected species
        carries the best photo's model confidence (what the photos' species_confidence holds)."""
        corrected = next((p for p in photos if p.manual_is_bird is not None), None)
        if corrected is None:
            return vote_species, vote_p
        if not corrected.manual_is_bird or not corrected.manual_species:
            return None, None
        return corrected.manual_species, max((p.model_confidence or 0.0) for p in photos
                                             if p.manual_is_bird and p.manual_species == corrected.manual_species)

    def _majority(self, members: list[Capture]) -> Vote | None:
        """No embeddings (migration window) or no bank: the most common model species, ties by confidence."""
        named = [p for p in members if p.model_species]
        if not named:
            return None
        counts = Counter(p.model_species for p in named)
        best = max(counts, key=lambda s: (counts[s], max(p.model_species_confidence or 0 for p in named if p.model_species == s)))
        return Vote(best, max(p.model_species_confidence or 0 for p in named if p.model_species == best))

    @staticmethod
    def _p_for(probs: np.ndarray | None, where: dict[str, np.ndarray], species: str, p: Capture) -> float | None:
        """The photo's own p for `species` (its own scoring), else its model's if it named that species."""
        if probs is not None and species in where:
            return float(probs[where[species]].max())
        return p.model_species_confidence if p.model_species == species else None

    def _unpublish_non_bird(self, p: Capture, is_bird: bool, changes: list[Change]) -> bool:
        """A photo that is no bird leaves the gallery whatever its publish state (`forced` and
        `hidden` too; a species-only change keeps them). Records a Change when the species-change
        check didn't, so its old species/day is re-ranked. True when a state was cleared."""
        if is_bird or p.published is None:
            return False
        self._store.set_published(p.id, None)
        if not any(ch.capture_id == p.id for ch in changes):
            changes.append(Change(p.id, p.species, None, p.captured_at))
        return True

    def _publish(self, changes: list[Change], rerank=(), sync: bool = False) -> None:
        """Re-rank each (species, local day) touched once: the old and new species of every change,
        plus `rerank` (same name, new confidence). A 30-photo rename is two re-ranks, not sixty.
        `sync`: a published state was cleared here, so the mirror must sync even if no re-rank
        changes anything (a cleared `forced` photo held no slot; a renamed photo's old slot may
        stay empty)."""
        if self._publisher is None:
            return
        if sync:
            self._publisher.notify()
        todo: dict[tuple[str, datetime], datetime] = {}
        pairs = [(sp, ch.captured_at) for ch in changes for sp in (ch.old_species, ch.new_species)]
        for sp, when in [*pairs, *sorted(rerank, key=lambda r: (r[1], r[0]))]:
            if sp:
                todo.setdefault((sp, local_day_bounds(when)[0]), when)
        for (sp, _day), when in todo.items():
            try:
                self._publisher.evaluate_day(sp, when)
            except Exception:
                log.exception("publish re-rank failed for %s", sp)

    # --- close / alert -------------------------------------------------------------
    def tick(self, now: datetime | None = None) -> None:
        """Close visits quiet for `gap` (resolve, close, alert if pending) and alert pending visits
        open for `ALERT_AFTER` with the vote so far. Called by the pipeline worker every few seconds."""
        now = now or datetime.now(timezone.utc)
        with self._lock:
            gap = timedelta(seconds=self._live.get().visits.gap_seconds)
            for v in self._store.open_visits():
                if v.ended_at < now - gap:
                    self.resolve(v.id)
                    self._store.close_visit(v.id)
                    v = self._store.get_visit(v.id)
                    if v is not None and v.alert == "pending":
                        self._alert(v, now)
                elif v.alert == "pending" and now - v.started_at >= timedelta(seconds=ALERT_AFTER):
                    self.resolve(v.id)
                    v = self._store.get_visit(v.id)
                    if v is not None:
                        self._alert(v, now)

    def _alert(self, v: Visit, now: datetime) -> None:
        late = now - v.ended_at > LATE
        if late or not v.species:
            self._store.set_visit_alert(v.id, "skipped")
            log.info("visit %d: alert skipped (%s)", v.id, "late" if late else "no species")
            return
        best = self._best_photo(v)
        if best is None or self._notifier is None:
            self._store.set_visit_alert(v.id, "skipped")
            return
        first_seen = self._store.count_visits_with_species(v.species) == 1
        try:
            reason = self._notifier.consider(best.id, self._store.photos_dir / best.photo, v.species,
                                             best.species_confidence or v.species_confidence or 0.0, best.captured_at, first_seen)
        except Exception:
            log.exception("alert decision failed for visit %d", v.id)
            reason = None
        self._store.set_visit_alert(v.id, "sent" if reason else "skipped")
        if reason:
            log.info("alert queued for visit %d (%s, %s)", v.id, v.species, reason)

    def _best_photo(self, v: Visit) -> Capture | None:
        photos = [p for p in self._store.visit_photos(v.id) if p.is_bird and p.species == v.species]
        return max(photos, key=lambda p: (p.species_confidence or 0.0, -p.id), default=None)

    # --- corrections -----------------------------------------------------------------
    def correct(self, capture_id: int, label: str) -> None:
        """`not_bird` | `bird_unknown` | `species:<name>` | `clear`; ValueError for anything else."""
        with self._lock:
            c = self._store.get(capture_id)
            if c is None:
                raise KeyError(capture_id)
            if label == "clear":
                if c.visit_id is None:
                    self._store.clear_manual_single(c.id)
                    c = self._store.get(c.id)
                    if self._is_member(c):
                        # the model says bird: it joins/creates a visit like a freshly classified
                        # photo (never alerts), and gets an embedding from the backfill if it has none
                        self._store.queue_embedding(c.id)
                        self.resolve(self.assign(c, live=False))
                    else:
                        self.resolve_single(c.id)
                else:
                    self._store.clear_manual(c.visit_id)
                    for p in self._store.visit_photos(c.visit_id):
                        if not self._is_member(p):      # back to a model non-bird: it leaves the visit
                            self._store.detach_from_visit(p.id)
                            self.resolve_single(p.id)
                    self.resolve(c.visit_id)            # deleted when no photo is left
                log.info("capture %d: correction cleared", capture_id)
                return
            if label == "not_bird":
                is_bird, species = False, None
            elif label == "bird_unknown":
                is_bird, species = True, None
            elif label.startswith("species:"):
                name = label[len("species:"):].strip()
                tid = self._bank.resolve(name) if self._bank is not None else None
                if tid is None:
                    raise ValueError(f"unknown species {name!r}")
                row = int(np.nonzero(self._bank.ids == tid)[0][0])
                is_bird, species = True, self._name_of_row(row)
            else:
                raise ValueError(f"bad label {label!r}")
            now = datetime.now(timezone.utc)
            if is_bird and c.visit_id is None:
                self._store.set_manual(c.id, is_bird=True, species=species, at=now)
                vid = self.assign(self._store.get(c.id), live=False)
            else:
                vid = c.visit_id
            if vid is not None:
                self._store.set_manual_visit(vid, is_bird=is_bird, species=species, at=now)
                n = len(self._store.visit_photos(vid))
                self.resolve(vid)
            else:
                self._store.set_manual(c.id, is_bird=is_bird, species=species, at=now)
                n = 1
                self.resolve_single(c.id)
            log.info("capture %d: corrected to %s (%d photos)", capture_id, label, n)

    # --- deletes ------------------------------------------------------------------------
    def photo_removed(self, visit_id: int | None) -> None:
        if visit_id is None:
            return
        with self._lock:
            self.resolve(visit_id)   # deletes the visit when empty
