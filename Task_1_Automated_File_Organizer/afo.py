import os
import shutil
import datetime
from pathlib import Path

def automated_file_organizer(target_directory):
    # No such directory in the system
    target_dir_Path = Path(target_directory)
    if not(target_dir_Path.is_dir()):
        print(f"There is no such directory {target_directory} in the system! Please, check again on the directory")
        return 
    else:   
        # For checking whether there were any files in the directory or not
        has_files = False
        # Scanning the target directory for each file to be moved
        for item in target_dir_Path.iterdir():
            if item.is_file():
                moved_as_duplicate = False
                has_files = True
                src_file_path = f"{target_directory}/{item.name}" 
                # If the folder based on the file extension wasn't created yet
                if not(os.path.isdir(f"{target_directory}/{item.suffix[1:].upper()}")):
                    os.makedirs(f"{target_directory}/{item.suffix[1:].upper()}")
                folder = Path(f"{target_directory}/{item.suffix[1:].upper()}")
                # Scanning the folder for checking if there were duplicate file, and moving the file to that folder
                for item_2 in folder.iterdir():
                    # In case of duplicate files
                    if item.name == item_2.name:
                        print(f"Duplicate file: {item.name}")
                        moved_as_duplicate = True
                        now = datetime.datetime.now()
                        timestamp = now.strftime("%Y-%m-%d_%H-%M-%S-%f")
                        item_duplicate = Path(f"{target_directory}/{item.suffix[1:].upper()}/{item_2.stem}_{timestamp}{item_2.suffix}")
                        # Handling PermissionError, or OSError raised from shutil.move() function
                        try:
                            shutil.move(src_file_path, item_duplicate)
                            print(f"Moved {item.name} from {src_file_path} to {item_duplicate}")
                        except PermissionError:
                            print(f"Permission error for moving {src_file_path}. Skipping")
                        except OSError as e:
                            print(f"Error while moving {src_file_path}: {e} \nSkipping")
                        break
                    else:
                        continue
                if not(moved_as_duplicate == True):
                    dst_path = Path(f"{target_directory}/{item.suffix[1:].upper()}/{item.name}")
                    # Handling PermissionError, or OSError raised from shutil.move() function
                    try:
                        shutil.move(src_file_path, dst_path)
                        print(f"Moved {item.name} from {src_file_path} to {dst_path}")
                    except PermissionError:
                        print(f"Permission error for moving {src_file_path}. Skipping")
                    except OSError as e:
                        print(f"Error while moving {src_file_path}: {e} \nSkipping")
        # No files in the target directory
        if not(has_files):
            print("No files existing in the directory!")

automated_file_organizer("C:\\Elevvo Internship\\Tasks\\Task_1_Automated_File_Organizer\\Target Folder")                
# if not(os.path.isdir(f"./{url.suffix[1:].upper()}")):
#     os.mkdir(f"./{url.suffix[1:].upper()}")