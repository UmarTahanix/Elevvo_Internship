This CLI tool takes a target directory as argument, and sorts its files into subfolders named after the extension of each file, 
like ".pdf" files are moved to "PDF" folder, ".txt" files are moved to "TXT" folder, etc.
If a duplicate file is found in one of the folders, the moved file's name is appended to it the timestamp for distinguishing it, and not overwriting the existing file

If the target directory doesn't exist in the system, a string is printed, showing that there is no such directory in the system

If the file moving raised exception, from missing permission, or the file being locked / used by another process, a string is printed, indicating that error happened when moving the file, and skipping that file
