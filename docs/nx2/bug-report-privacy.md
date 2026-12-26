# Privacy of bug reports

Lichii has two kinds of reports: the ones you make with **Ctrl+F12** or **Help → Report a Bug**, and small automatic ones that are off until you turn them on.

## Automatic reports

Lichii asks once whether it may send these. You can change your answer in **Settings → Diagnostics → Send automatic reports**. With a yes, Lichii sends a small report when a game crashes, the graphics driver fails or a game doesn't start. A card gives you 8 seconds to stop it.

It holds:

- what went wrong, and where in the code of Lichii, the system or the graphics driver
- the game's ID and version, and the Lichii build
- the Lichii settings that affect games, if you changed them
- your processor, memory size, graphics card, driver and system
- how much memory your PC and graphics card have, how much was left, and how much Lichii used. If a request for more memory was refused, also its size
- if graphics can't start, the name of the Vulkan error and the number of graphics cards
- the date, without the time. The server also keeps when the report arrived

It never holds your name, your PC's user name, file paths, screenshots, logs, save files or accounts, and it has no ID of you or your PC.

You can read and delete each one that was sent in **Settings → Diagnostics → Bug reports**. Lichii keeps the last 50 reports there.

The rest of this page is about the reports you make yourself, except where it says all reports.

## You decide what is sent

Lichii sends a report you make only after you press **Send**. When the panel opens, it asks the server how large a report may be, and that request holds only Lichii's version. You can save the ZIP on your PC instead. Some builds can only save.

## What is in a report

- the text you type
- if a game is running: a screenshot, the game's images and shaders from that moment, and which shaders Lichii could not run and why
- Lichii's logs, also from the last time you used it, with the names of folders, game files and mods
- the names and sizes of the files in the mods you turned on. People choose these names, so they can say anything. The files themselves are not included
- your settings, and your PC's hardware and system
- what Lichii was doing, how busy your graphics card was, how long frames waited for your screen, and recent crashes

## A report is not anonymous

Lichii removes your PC's user name, your Lichii and profile names, room chat, and your Web Service and Multiplayer settings. It can miss something, a name can be visible in the screenshot, and the text you type is sent as it is. Your saves and keys are not included.

## Why we ask for it

To find and fix problems in Lichii.

## Who can see it

This is the same for all reports.

- Zortos runs the private report server. Only Lichii's maintainers can sign in to it.
- Reports go through Cloudflare, which sees your IP address. The report server doesn't store your address.
- A maintainer can send a summary of a problem to Capy, an AI coding service. It has the game, the Lichii build, the graphics card and driver, the system, the crash line and its call stack, each report's ID and time, and the first 300 characters you typed. It doesn't have the ZIP, the screenshot, your settings or the rest of the log. If the summary isn't enough, a maintainer can also give an AI tool parts of the report.

## How long we keep it

Every report is deleted 90 days after it arrives. If the server runs out of space, the oldest ZIPs are deleted sooner. Your text and a short summary then stay until the 90 days are over. A summary that was already sent to Capy is not deleted with the report.

## How you see what happened to a report

This is the same for all reports.

**Settings → Diagnostics → Bug reports** shows what happened to each report you sent. For that, Lichii asks the report server when it starts, at most once a day, and when you open the list.

Lichii asks about each report on its own. It sends the report's ID, the random key it made for that one report, and your Lichii version. There is no ID of you or your PC. The server doesn't keep a record of these questions. As with sending, Cloudflare sees your IP address.

Lichii keeps these keys on your PC for your last 50 reports, both the automatic ones and the ones you make with Ctrl+F12. When you delete a report, its key goes too and Lichii stops asking.

**Still happens** sends the same three things, and that the problem isn't fixed for you. Nothing else is sent.

## How to delete a report

While a report is being sent, **Cancel** stops it and asks the server to delete what arrived. After that, you can delete your last 50 reports yourself in **Settings → Diagnostics → Bug reports**. That removes them from your PC and from the report server. For older ones, contact us with the report ID, which looks like LR-XXXX-XXXX.

## Your rights

Sending a report is your choice. You can ask us for a copy of your report or to delete it. You can also complain to your data protection authority. In the Netherlands, that is the Autoriteit Persoonsgegevens.

## Contact

Zortos: [github.com/zortos293](https://github.com/zortos293)
