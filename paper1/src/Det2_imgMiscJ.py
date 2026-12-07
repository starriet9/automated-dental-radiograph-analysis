from skimage import io, img_as_float
from matplotlib import pyplot as plt
import numpy as np

import os


img_dir = r'path\to\pa_keypointj_upper_merged\train'
allfilename_list = os.listdir(img_dir)
imgfilename_list = [fn for fn in allfilename_list if (('.jpg' in fn) or ('.png' in fn))]

tot_mean_list = []
perChannel_mean_list = []
for imgfilename in imgfilename_list:
    img_path = os.path.join(img_dir, imgfilename)
    image = io.imread(img_path)
    tot_mean_list.append(np.mean(image))
    perChannel_mean_list.append(np.mean(image, axis=(0,1)))
tot_mean_list = np.array(tot_mean_list)
perChannel_mean_list = np.array(perChannel_mean_list)
print('j) total {} img files were calculated...'.format(len(imgfilename_list)))
print('j) tot_mean_list shape:{}  perChannel_mean_list shape:{}'.format(tot_mean_list.shape, perChannel_mean_list.shape))
print('j) total mean:',np.mean(tot_mean_list))
print('j) total std:',np.std(tot_mean_list))
print('j) per channel(RGB) mean:',np.mean(perChannel_mean_list, axis=0))

print('j) per channel(RGB) stds:',np.std(perChannel_mean_list, axis=0))
