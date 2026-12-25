# Saves that aren't linked to a user

At start, Lichii can say that some saves aren't linked to a user. It found save folders that belong to none of the users in your profile settings.

**Don't delete these folders. They may hold your game progress.** The saves in them are still on disk, but games can't find them. It's safe to leave the folders where they are.

This can happen when the list of users was lost or replaced, or when your NAND folder comes from another install. Earlier versions of Eden and yuzu could also read the users from the wrong place if the NAND folder wasn't the default one.

## Getting your saves back

Close any other emulator that uses the same folder. Select a folder in the message to see the games it holds and when their saves last changed. A game without available name information is shown by its title ID. Then choose what to do:

- **Restore as a user** adds a user for the folder and leaves the save files where they are. Select the new user in your profile settings before you start a game.
- **Merge into a profile** adds the saves to a user you already have, but only for games that user has no save for. If both have a save for the same game, your user's save stays in use and the other one is in the backup. Your user doesn't need a save folder yet: Lichii makes it if it's missing. Lichii recommends a user when exactly one has no save for any of these games.
- **Back up and hide** moves the whole folder out of the active saves without linking it to a user.
- **Not now** changes nothing. Lichii can ask again at the next start.

Merging and backing up first make a checked copy of the whole folder under `save-recovery` in Lichii's user directory. The original folder is then renamed, not deleted, in case another program wrote to it in the meantime. Lichii shows both locations when it's done. If something fails, the original folder stays in place. On systems where Lichii can't move folders without the risk of replacing one, it offers only **Restore as a user** and **Not now**.

## Using the other save after a merge

If both had a save for the same game and you want the one from the backup:

1. In your profile settings, select the user you merged into.
2. Right-click the game and choose **Open folder → Save data**. This is the folder with the save your user has now.
3. Close Lichii and any other emulator that uses the same folder.
4. Move everything in that folder to a safe place outside the Lichii folder. Don't mix the two saves.
5. In the backup, open the folder named after the game's title ID, and copy everything in it into the folder from step 2.
6. Start Lichii and check the save in the game. You can swap them back later.
