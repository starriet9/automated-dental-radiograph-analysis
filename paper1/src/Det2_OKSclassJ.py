import json, os
import numpy as np

class OKS_j:
    """
    OKS (Object Keypoint Similarity) utilities.
    Can do: 1) compute OKS sigmas, 2) compute mean OKS.
    """

    def __init__(self, annos_dir:str, gt_anno_filename:str=None, oks_sigmasj:list=None):
        """
        Args:
            annos_dir (str): directory containing the annotation json files (manual annotations or model detections).
            gt_anno_filename (str): file name, inside annos_dir, of the annotation json to use as ground truth.
                              If not given, only OKS sigmas are computed.
            oks_sigmasj (list): (not used when computing OKS sigmas.) OKS sigma values as a Python list. If not given, default values are used.
        """
        self.annos_dir = annos_dir
        self.gt_anno_filename = gt_anno_filename
        if oks_sigmasj == None: print('j) oks_sigmasj is not set, set the default value for the 6 implant keypoints...')
        self.oks_sigmasj = np.array(oks_sigmasj) if oks_sigmasj != None else np.array([0.08953876, 0.08166177, 0.0193918, 0.01967773, 0.02095149, 0.02738186])
        print('j) oks_sigmasj:{}'.format(self.oks_sigmasj))
        self.flag_compute_OKS = True if gt_anno_filename != None else False

        gtdt_filename_list = [filename for filename in os.listdir(annos_dir) if '.json' in filename]
        assert len(gtdt_filename_list)==2, 'j) something is wrong!! there should be only 2 files in annos_dir, but it is not!!'
        if gt_anno_filename != None:
            if gtdt_filename_list[0] != gt_anno_filename:
                gtdt_order = [1,0]
                gtdt_filename_list[:] = [gtdt_filename_list[i] for i in gtdt_order]
            assert gtdt_filename_list[0] == gt_anno_filename, 'j) something is wrong!!'
            print('j) gt annojson:{}, dt annojson:{}'.format(gtdt_filename_list[0], gtdt_filename_list[1]))

        self.gtdt_anno_list = []
        for jsonfileName in gtdt_filename_list:
            jsonfile_path = os.path.join(annos_dir, jsonfileName)
            with open(jsonfile_path) as f:
                anno = json.load(f)
            print('j.debug) type of anno=json.load(f) is:', type(anno))
            if 'annotations' not in anno:
                anno = {'annotations': anno}
                self.flag_imginfo_in_allannos = False
            elif 'images' not in anno:
                self.flag_imginfo_in_allannos = False
            else:
                self.flag_imginfo_in_allannos = True
            self.gtdt_anno_list.append(anno)
            print('j) num of annotated objects in {}: {}'.format(jsonfileName, len(anno['annotations'])))
        self._sort_annos_j()

    def compute_meanOKS_j(self):
        assert self.flag_compute_OKS == True, 'j) set gt_anno_filename!!'
        assert len(self.sorted_tot_anlist1) == len(self.sorted_tot_anlist2), 'j) something is wrong!! num of ans is different!! (the matching function should already have made the counts equal)'
        oks_list = []
        for (an1, an2) in zip(self.sorted_tot_anlist1, self.sorted_tot_anlist2):
            oks = self.compute_OKS_j(an1['keypoints'], an2['keypoints'], an1['area'])
            oks_list.append(float(oks))
        self.oks_list = oks_list
        print('j) len(oks_list):', len(oks_list))
        print('j) oks_list:', oks_list)
        self.mean_oks = sum(oks_list)/len(oks_list)
        print('j) meanOKS:',self.mean_oks)

    def compute_OKS_j(self, dt_kpts, gt_kpts, area):
        """
        Compute OKS for one object.
        Uses the compute_kpts_oks function of the coco-analyze project.
        """
        g = np.array(gt_kpts)
        xg = g[0::3]
        yg = g[1::3]
        vg = g[2::3]
        assert( np.count_nonzero(vg > 0) > 0)
        d = np.array(dt_kpts)
        xd = d[0::3]
        yd = d[1::3]
        dx = xd - xg; dy = yd - yg
        variances = (self.oks_sigmasj * 2)**2
        e = (dx**2 + dy**2) / variances / (area+np.spacing(1)) / 2
        e=e[vg > 0]
        return np.sum(np.exp(-e)) / e.shape[0]

    def compute_OKSsigmas_j(self):
        """
        Final function for computing OKS sigmas: uses the annotation lists whose order was matched by _sort_annos_j, and compute_OKSsigmas_with_sortedannos_j.
        """
        self.compute_OKSsigmas_with_sortedannos_j(self.sorted_tot_anlist1, self.sorted_tot_anlist2)

    def _sort_annos_j(self):
        """
        Match the order of the object annotations between the annotation json files (currently two) of the same images,
        so that the annotations of each object can be paired. Used for computing OKS sigma values.
        """

        def imgid2filename(imgid, anno):
            imginfo_list = anno['images']
            for imginfo in imginfo_list:
                if imginfo['id'] == imgid:
                    return imginfo['file_name']

        def compute_objCloseness_byKP(obj1kp, obj2kp):
            """
            Args:
                obj1kp (list), obj2kp (list): lists of the form [x1,y1,v1,...,xn,yn,vn]. In this project each object has 6 keypoints, so n=6.
            Returns:
                mean_dsq (float): mean of the squared distances between the corresponding keypoints of the two objects.
            """
            assert len(obj1kp)==len(obj2kp) and len(obj1kp)%3==0, 'j) something is wrong!!'
            if int(len(obj1kp)/3) != 6: print('j) num of keypoints per obj is {}. Warning: It is NOT 6! the original implant project is using 6kps in one implant.'.format(int(len(obj1kp)/3)))
            obj1kp = np.asarray(obj1kp)
            obj2kp = np.asarray(obj2kp)
            obj1kp_x = obj1kp[0::3]
            obj1kp_y = obj1kp[1::3]
            obj2kp_x = obj2kp[0::3]
            obj2kp_y = obj2kp[1::3]
            dsq = (obj1kp_x-obj2kp_x)**2+(obj1kp_y-obj2kp_y)**2
            mean_dsq = np.sum(dsq)/obj1kp_x.size
            return mean_dsq

        filenameOrImgid2anlist_list = []
        for anno in self.gtdt_anno_list:

            tot_anlist = anno['annotations']
            filenameOrImgid2anlist = {}
            for an in tot_anlist:
                if self.flag_imginfo_in_allannos == True:
                    filenameOrImgid = imgid2filename(an['image_id'], anno)
                else:
                    filenameOrImgid = an['image_id']

                if filenameOrImgid in filenameOrImgid2anlist: filenameOrImgid2anlist[filenameOrImgid].append(an)
                else: filenameOrImgid2anlist[filenameOrImgid] = [an]

            filenameOrImgid2anlist_list.append(filenameOrImgid2anlist)

        filenameOrImgid_list = [filenameOrImgid_key for filenameOrImgid_key in filenameOrImgid2anlist_list[0]]

        tot_anlist1=[]
        tot_anlist2=[]
        for filenameOrImgid in filenameOrImgid_list:
            anlist1 = filenameOrImgid2anlist_list[0][filenameOrImgid]
            anlist2 = filenameOrImgid2anlist_list[1][filenameOrImgid]
            if self.flag_imginfo_in_allannos == True:
                assert len(anlist1)==len(anlist2), 'j) MAYBE something is wrong!! both files are human annotations, so the number of objects should not differ'
            else:
                if len(anlist1)!=len(anlist2):
                    imgfilename = imgid2filename(anlist1[0]['image_id'], self.gtdt_anno_list[0])
                    print('j) (WARNING) in {}(imgid:{}), num of ans is different btw gt and dt!! gt:{}ans, dt:{}ans!!'.format(imgfilename, anlist1[0]['image_id'], len(anlist1), len(anlist2)))

            if len(anlist1)==1 and len(anlist2)==1:
                tot_anlist1.extend(anlist1)
                tot_anlist2.extend(anlist2)
                continue

            detObjClosenessMat_for1img = np.zeros((len(anlist1), len(anlist2)))

            for idx1, an1 in enumerate(anlist1):
                for idx2, an2 in enumerate(anlist2):
                    detObjClosenessMat_for1img[idx1, idx2] = compute_objCloseness_byKP(an1['keypoints'], an2['keypoints'])

            lowtohigh_sorted_ind = np.unravel_index(np.argsort(detObjClosenessMat_for1img, axis=None), detObjClosenessMat_for1img.shape)
            minlen = min(len(anlist1), len(anlist2))
            matchedIdxTup_list = [idx_tup for idx_tup in zip(*lowtohigh_sorted_ind)][:minlen]
            matchedIdxTup_sorted_list = sorted(matchedIdxTup_list, key=lambda tup: tup[0])

            anlist2_sorted = [anlist2[IdxTup[1]] for IdxTup in matchedIdxTup_sorted_list]

            filenameOrImgid2anlist_list[1][filenameOrImgid] = anlist2_sorted

            tot_anlist1.extend(anlist1[:minlen])
            tot_anlist2.extend(anlist2_sorted)

        self.sorted_tot_anlist1 = tot_anlist1
        self.sorted_tot_anlist2 = tot_anlist2

    def compute_OKSsigmas_with_sortedannos_j(self, sorted_tot_anlist1, sorted_tot_anlist2):
        """
        Print OKS sigma values using the order-matched annotation lists (currently two).
        """
        anlist_list = [sorted_tot_anlist1, sorted_tot_anlist2]
        d2_over_s2_summed = np.zeros(6)
        for tup in zip(*anlist_list):

            diffs = np.array(tup[0]['keypoints'])-np.array(tup[1]['keypoints'])
            print('j) diffs:',diffs)
            squareds = diffs**2
            dsquareds = squareds[0::3]+squareds[1::3]
            d2_over_s2_summed += dsquareds/tup[0]['area']
        print('j) number of annotated objects in the first and second annotation: {}, {}'.format(len(anlist_list[0]), len(anlist_list[1])))
        var6 = d2_over_s2_summed/len(anlist_list[0])
        oks_sigmas = np.sqrt(var6)
        self.oks_sigmasj = oks_sigmas
        print('j) OKS sigmas:', oks_sigmas)


if __name__ == "__main__":

    oks_j = OKS_j(r'path\to\for_OKS_simgas', 'pa_keypoint_validation.json')
    oks_j.compute_meanOKS_j()
