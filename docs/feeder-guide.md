# Your birdy: getting started

A small camera behind your window photographs the birds at your feeder, keeps the photos that
show a bird, and names the species. The card is ready: there is nothing to install.

In the box: a camera with its flat cable, and a memory card.
You need: your Raspberry Pi 4 with its power supply, and your home Wi-Fi switched on.

## 1. Attach the camera

Do this with the Pi **unplugged**.

1. Find the slot marked **CAMERA** on the Pi, between the small HDMI sockets and the round
   audio socket.
2. Lift the black clip of that slot by its two ends. It moves up a few millimetres.
3. Push the flat cable straight in, with the shiny metal contacts facing the HDMI sockets.
4. Press the black clip back down. The cable should sit straight and not pull out.

## 2. Start it

1. Push the memory card into the slot under the Pi, contacts up.
2. Put the Pi where the camera looks at the feeder through the window, lens close to the glass.
3. Plug in the power.

## 3. Wait 20 minutes

The first time, the Pi installs everything by itself. It needs your Wi-Fi for this. Leave it
plugged in.

## 4. Open the page

On a phone or computer on your home Wi-Fi, open:

**http://birdy.local:8000/settings**

If it does not open: go to `http://fritz.box`, look in the list of devices for **birdy**, and
open `http://` + the numbers shown there + `:8000/settings`.

## 5. Show it the feeder

In the **Camera** part of the page:

1. You see the live picture. Move the Pi until the feeder is in view.
2. If the picture is not sharp, press **Refocus**.
3. Set the watch area: a shape lies over the picture. Drag its corners until it surrounds the
   feeder. Tap the picture to add a corner, tap a corner to remove it.
4. Press **Save** at the bottom of the menu.

From now on every bird is photographed. The photos are at **http://birdy.local:8000**.

## 6. Messages on your phone (if you like)

The **Messages** part of the page has a short guide, **How to set this up**, for getting a
Telegram message with a photo at each bird visit.

## 7. Updates

When Yassine says there is a new version: open the page, go to **System**, press
**Update birdy**. It takes a few minutes and comes back by itself. Leave the power plugged in
while it runs.

## 8. If it does not work

If the page still does not open after an hour, first try a network cable from the Pi to the
FRITZ!Box, unplug the power, plug it in again and wait 20 minutes. If that does not help:

1. Unplug the Pi and take the card out.
2. Put the card in a computer. A drive named **bootfs** appears.
3. Send the file **birdy-install.log** from that drive to Yassine.

---

Only needed if Yassine asks for it:

Pi user: ______________________  Password: ______________________
