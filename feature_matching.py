import matplotlib.pyplot as plt

import numpy as np
from skimage import io
from skimage.transform import AffineTransform
from skimage.measure import ransac
from skimage.color import rgb2gray, rgba2rgb
from skimage.feature import match_descriptors, plot_matches, SIFT
from matplotlib.patches import ConnectionPatch
from scipy.spatial.distance import cdist

img1 = io.imread("Rainier1.png")
img2 = io.imread("Rainier2.png")

#MATCH DESCRIPTERS !!!!!!!!!!
def keypoint_matcher(descriptors1, descriptors2):
    distance = cdist(descriptors1, descriptors2, "euclidean")
    img1_indices = np.arange(descriptors1.shape[0])
    img2_indices = np.arange(descriptors2.shape[0])
    img1toimg2_matches = np.argmin(distance, axis=1)
    img2toimg1_matches= np.argmin(distance, axis=0)

    #indices1 is equal to the keypoint indices of img1 that are equal with all of the crosschecked match indiices between img1 and img2
    indices1 = img1_indices[img1_indices == img2toimg1_matches[img1toimg2_matches]]
    #indices2 is equal to the keypoint indices of img2 that are equal with all of the crosschecked match indicies between img2 and img1
    indices2 = img2_indices[img2_indices == img1toimg2_matches[img2toimg1_matches]]
    return indices1, indices2 

    #print(distance.shape)

def plot_matches(indices1, indices2,keypoints1, keypoints2):
    dst = keypoints1[indices1]
    src = keypoints2[indices2]

    fig = plt.figure(figsize=(8, 4))
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    ax1.imshow(img1, cmap='gray')
    ax2.imshow(img2, cmap='gray')

    for i in range(src.shape[0]):
        coordB = [dst[i, 1], dst[i, 0]]
        coordA = [src[i, 1], src[i, 0]]
        con = ConnectionPatch(xyA=coordA, xyB=coordB, coordsA="data", coordsB="data",
                              axesA=ax2, axesB=ax1, color="red")
        ax2.add_artist(con)
        ax1.plot(dst[i, 1], dst[i, 0], 'ro')
        ax2.plot(src[i, 1], src[i, 0], 'ro')
    plt.show()
    
def main():
    global img1
    global img2
    
    
    if (img1.ndim == 3 and img1.shape[2] == 4):
            img1 = rgba2rgb(img1)
            
    if (img2.ndim == 3 and img2.shape[2] == 4):
            img2 = rgba2rgb(img2)
            
            
    # Extract keypoints from image using SIFT
    img1_gray = rgb2gray(img1)
    img2_gray = rgb2gray(img2)
    detector1 = SIFT()
    detector2 = SIFT()
    detector1.detect_and_extract(img1_gray)
    detector2.detect_and_extract(img2_gray)
    
    #keypoints are individual pixels, descriptors are the area around that keypoint scaled by sigma
    keypoints1 = detector1.keypoints
    descriptors1 = detector1.descriptors
    keypoints2 = detector2.keypoints
    descriptors2 = detector2.descriptors
    #we pass descriptors as they are the primary speciality of SIFT, as features become scale invariant.
    indices1, indices2 = keypoint_matcher(descriptors1, descriptors2)
    plot_matches(indices1, indices2, keypoints1, keypoints2)


main()
