import os, json

def del_nonexistimg_anno(original_anno_json_path, output_path_with_filename, train_imgs_path):
    """
    Keep only the annotations of the selected images in an annotation json file and delete the annotations of all other images.
    Written to separate upper-jaw and lower-jaw implants.
        - Use this when only part of the combined upper/lower dataset is needed, e.g. only upper-jaw or only lower-jaw implants.
        - The images have to be selected by hand.
        - Put the wanted images in a folder and run this function; annotations of images not in the folder are deleted from the json file.
    Args:
        original_anno_json_path: path of the annotation json file (including the file name).
        train_imgs_path: directory containing the images to train on. Annotations of images not in this directory are deleted.
    Returns:
        None.
    Example:
        del_nonexistimg_anno(COCOformated_anno_json_pathj, COCOformated_anno_json_pathj, train_imgs_pathj)
    """

    exist_imgs_list = os.listdir(train_imgs_path)
    exist_imgs_set = set(exist_imgs_list)

    with open(original_anno_json_path) as f:
        anno = json.load(f)

    anno["images"][:] = [img_info for img_info in anno["images"] if img_info["file_name"] in exist_imgs_set]
    exist_img_id_list = [img_info["id"] for img_info in anno["images"]]
    exist_img_id_set = set(exist_img_id_list)
    anno["annotations"][:] = [anno_info for anno_info in anno["annotations"] if anno_info["image_id"] in exist_img_id_set]

    with open(output_path_with_filename, 'w') as f:
        json.dump(anno, f)
