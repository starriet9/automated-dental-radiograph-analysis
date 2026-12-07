import json

COCOformated_anno_json_pathj = "./anno_testj/keypoints.json"

def use_partial_points(original_anno_json_path, output_path, *select_opt):
    """
    Convert an annotation json file so that only some of the keypoints are kept.
        - Each implant is annotated with 6 keypoints; use this to train/test with only some of them.
        - Example: use only the left and right bone-level points (2 in total).
        - The number of keypoints in the cfg must then be changed accordingly.
    Args:
        original_anno_json_path (str): path of the annotation json file.
        output_path (str): path where the modified annotation json file is written.
        *select_opt (*args): any of 0,1,2,3,4,5. Selects which keypoints to keep (the others are removed).
                            The order is "boneright", "boneleft", "apexright", "apexleft", "topright", "topleft" (the order in the annotation file).
                            E.g. 0,1 keeps br,bl; 4,5 keeps tr,tl; 0,1,4,5 keeps br,bl,tr,tl.
    What it does:
        Keeps only the selected keypoints of the original json file and writes the modified json file to the output path.
    Returns:
        None.
    """

    with open(original_anno_json_path) as f:
        ori_anno = json.load(f)

    ori_anno["categories"][0]["keypoints"] = [ori_anno["categories"][0]["keypoints"][i] for i in select_opt]
    del ori_anno["categories"][0]["skeleton"]
    del ori_anno["categories"][0]["keypoint_colors"]

    for _, each_anno in enumerate(ori_anno["annotations"]):
        newKeypointsList = []
        for i in select_opt:
            for kp_val in each_anno["keypoints"][3*i:3*i+3]:
                newKeypointsList.append(kp_val)
        each_anno["keypoints"] = newKeypointsList
        each_anno["num_keypoints"] = len(select_opt)

    for imgdict in ori_anno["images"]:
        del imgdict["events"]
    for annodict in ori_anno["annotations"]:
        del annodict["events"]

    with open(output_path+'/modified_annoj.json', 'w') as f:
        json.dump(ori_anno, f)


use_partial_points(COCOformated_anno_json_pathj, "./anno_testj" ,0,1,4,5)
