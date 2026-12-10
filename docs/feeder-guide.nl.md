# Je birdy: aan de slag

Een kleine camera achter je raam fotografeert de vogels aan je voederplek, bewaart de foto's
waar een vogel op staat en geeft de soort een naam. De kaart is klaar: je hoeft niets te
installeren.

In de doos: een camera met een platte kabel, en een geheugenkaart.
Je hebt nodig: je Raspberry Pi 4 met zijn voeding, en je wifi thuis moet aanstaan.

## 1. Sluit de camera aan

Doe dit terwijl de Pi **niet in het stopcontact** zit.

1. Zoek op de Pi de sleuf met het opschrift **CAMERA**, tussen de kleine HDMI-aansluitingen en
   de ronde audio-aansluiting.
2. Trek het zwarte klemmetje van die sleuf aan beide uiteinden omhoog. Het komt een paar
   millimeter omhoog.
3. Schuif de platte kabel er recht in, met de blinkende metalen contacten naar de
   HDMI-aansluitingen gericht.
4. Druk het zwarte klemmetje weer omlaag. De kabel moet recht zitten en mag niet loskomen.

## 2. Zet hem aan

1. Schuif de geheugenkaart in de sleuf aan de onderkant van de Pi, met de contacten naar boven.
2. Zet de Pi zo dat de camera door het raam naar de voederplek kijkt, met de lens dicht bij
   het glas.
3. Steek de voeding in het stopcontact.

## 3. Wacht 5 minuten

De Pi start op en maakt verbinding met je wifi. Laat hem in het stopcontact zitten.

## 4. Open de pagina

Open op een telefoon of computer die op je wifi thuis zit:

**http://birdy.local:8000/settings**

Gaat de pagina niet open? Ga naar `http://fritz.box`, zoek in de lijst met apparaten naar
**birdy**, en open `http://` + de cijfers die daar staan + `:8000/settings`.

## 5. Toon hem de voederplek

In het deel **Camera** van de pagina:

1. Je ziet het livebeeld. Verschuif de Pi tot de voederplek in beeld is.
2. Is het beeld niet scherp, druk dan op **Refocus**.
3. Stel het kijkgebied in: over het beeld ligt een vorm. Sleep de hoeken tot de vorm rond de
   voederplek ligt. Tik op het beeld om een hoek toe te voegen, tik op een hoek om hem weg te
   halen.
4. Druk onderaan het menu op **Save**.

Vanaf nu wordt elke vogel gefotografeerd. De foto's staan op **http://birdy.local:8000**.

## 6. Berichten op je telefoon (als je wil)

In het deel **Messages** van de pagina staat een korte uitleg, **How to set this up**, om bij
elk vogelbezoek een Telegram-bericht met een foto te krijgen.

## 7. Updates

Als Yassine zegt dat er een nieuwe versie is: open de pagina, ga naar **System** en druk op
**Update birdy**. Dat duurt een paar minuten en de pagina komt vanzelf terug. Laat de voeding
in het stopcontact zolang de update loopt.

## 8. Als het niet werkt

Gaat de pagina na een kwartier nog altijd niet open, probeer dan eerst een netwerkkabel van de
Pi naar de FRITZ!Box: trek de voeding uit, steek ze weer in en wacht 5 minuten. Helpt dat niet:

1. Trek de voeding van de Pi uit en haal de kaart eruit.
2. Steek de kaart in een computer. Er verschijnt een schijf met de naam **bootfs**.
3. Stuur het bestand **birdy-install.log** van die schijf naar Yassine.

---

Alleen nodig als Yassine erom vraagt:

Pi-gebruiker: ______________________  Wachtwoord: ______________________
