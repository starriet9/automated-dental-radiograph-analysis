import json, os

def merge_anno_files(annofiles_path, out_path_with_filename):
    """
    Merge several COCO-format annotation json files into one file.
    Args:
        annofiles_path: directory containing the COCO-format annotation json files.
        out_path_with_filename: path of the merged json file to save.
    What it does:
        - Merges the annotation json files into one file and saves it at out_path_with_filename.
        - Reports conflicts, e.g. when image ids overlap between the json files.
    Returns:
        None.
    """
    all_list = os.listdir(annofiles_path)
    jsonfile_list = [name for name in all_list if ".json" in name]
    print('list of filenames that contains ".json":', jsonfile_list)
    print('above files will be merged into one json file.')

    if len(jsonfile_list) == 0:
        raise ValueError('there is no json file!')
    if len(jsonfile_list) == 1:
        print('there is only one json file! no need to merge! j')
        return

    filepath = os.path.join(annofiles_path, jsonfile_list[0])
    with open(filepath) as f:
        anno1 = json.load(f)

    for name in jsonfile_list[1:]:
        filepath = os.path.join(annofiles_path, name)
        with open(filepath) as f:
            anno2 = json.load(f)
        anno1 = merge_two_anno_obj(anno1, anno2)

    with open(out_path_with_filename, 'w') as f:
        json.dump(anno1, f)


def merge_two_anno_obj(anno1, anno2):
    """
    Args:
        anno1, anno2: the two annotation objects (dictionaries deserialized from json files) to merge.
    Returns:
        merged annotation object (dictionary).
    """

    anno1_imgid_list = [imginfo["id"] for imginfo in anno1["images"]]
    anno2_imgid_list = [imginfo["id"] for imginfo in anno2["images"]]
    anno1_imgid_set = set(anno1_imgid_list)
    for i in anno2_imgid_list:
        if i in anno1_imgid_set:
            raise ValueError('two different annotation json files have at least one same image id!!! j')

    anno1_category_list = anno1["categories"]
    anno2_category_list = anno2["categories"]

    ## first, check the number of elements in both "categories" list.
    if len(anno1_category_list) != len(anno2_category_list):
        raise ValueError('two different annotation json files have different number of categories!!! j')

    categories_same_flag = True
    for i in anno1_category_list:
        if i not in anno2_category_list:
            categories_same_flag = False
    if not categories_same_flag:
        print('j) category mismatch found! Assuming one file was annotated after COCO Annotator was set up again (the category id differs); continuing on that assumption.')
        print('j) i.e. all category ids will be set to the original value, 1.')
        for cateList in [anno1_category_list, anno2_category_list]:
            if len(cateList)!=1: raise ValueError('j) the category list does not contain exactly one category!')
        for cate in [anno1_category_list[0], anno2_category_list[0]]:
            print('j) categori id: ', cate["id"])
            cate["id"] = 1
        for anno in [anno1, anno2]:
            for imginfo in anno["images"]:
                imginfo["category_ids"] = [1]

    anno1_annoid_list = [annoinfo["id"] for annoinfo in anno1["annotations"]]
    anno2_annoid_list = [annoinfo["id"] for annoinfo in anno2["annotations"]]
    anno1_annoid_set = set(anno1_annoid_list)
    for i in anno2_annoid_list:
        if i in anno1_annoid_set:
            raise ValueError('two different annotation json files have at least one same annotation id!!! j')
    for anno in [anno1, anno2]:
        for annoinfo in anno["annotations"]:
            annoinfo["category_id"]=1

    merged_anno = {
        "images": anno1["images"] + anno2["images"],
        "categories": anno1["categories"],
        "annotations": anno1["annotations"] + anno2["annotations"],
    }

    return merged_anno


merge_anno_files(r"path\to\PA_kp_val_uplowMixed", r"path\to\PA_kp_val_uplowMixed\pa_kp_val_uplowMixed_upPAs_lowPAs.json")
