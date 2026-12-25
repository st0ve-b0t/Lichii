# Autopilot: performance tests with nobody there

`EDEN_NX2_AUTOPILOT_RECORD=<file>` records the controller from the boot to a spot in the game.
`EDEN_NX2_AUTOPILOT=<file>` plays it back, so that a timed test or an A/B cycle can measure there.
Use absolute paths. Both are off by default; then there is no thread, no screenshot and no copy.

## Recording

1. Start the game with `EDEN_NX2_AUTOPILOT_RECORD`. It runs on a copy of the saves.
2. Load the save and walk to the spot. Wait for each picture to settle before a press, and press
   once. A short walk that ends against a wall, a fence or a tree is best: it stops the player at
   the same point even when the walk was a little longer or shorter.
3. Leave the controller alone. After 20 s with a still picture the log says `RECORDED`.

The file is text: for each group of input the scene before it (seconds waited, seconds the picture
held, seconds the draws held, draws a frame, a 32x18 brightness picture), then the inputs with their
time in the group. Only buttons and sticks of player 1 (or the handheld controller) are recorded, not
motion, mouse or touch. Home and Capture are left out.

## Playback

Boots, shader builds and loads take a different time in every run, so time alone starts nothing:

- A group of input starts once frames are coming, the draws a frame are like the recorded ones, and
  the picture before it has been there as long as in the recording (3 s at most). When the picture
  moves by itself (a title), the recorded wait and the draws decide. After a walk a rough match of the
  picture will do.
- Within a group the inputs keep their time. A frame of more than 0.1 s stops that clock, as the game
  caps its own time step there, and everything is let go after 0.3 s without a frame.
- When the picture stays as it was before a press that changed it in the recording, the press comes
  again, 5 times at most. A walk never does.
- At the end the picture and the draws have to match the recorded ones for 5 s: `ARRIVED`. Only then
  do `EDEN_NX2_TIMED_TEST` and `EDEN_NX2_AB_CYCLE` see frames. The sticks stay at rest until the game
  closes, so a drifting one can't move the player.
- Otherwise a line says why it gave up (`GAVE UP`), and nothing is held any more. Every wait has a
  limit: three times the recorded one and a minute, 10 minutes more for the first one.

All lines start with `Autopilot | `. The user selector takes the current user without asking, and the
game doesn't pause in the background, while either variable is set.

## Saves

Nothing an autopilot run saves reaches the player's saves. When recording starts, the saves of the
title and the system saves are copied to `<file>.save`; the game then runs on `<file>.run`, a copy of
that. Each playback makes `<file>.run` anew from `<file>.save`, so it always starts from the save of
the recording, even when the player went on. If a copy can't be made, the game gets an empty save
directory and the autopilot gives up. The copies hold the player's save: keep them private.
