import math

import numpy as np
import PIL.Image as Image
import matplotlib.pyplot as plt
import scipy.ndimage as ndi
from matplotlib.patches import ConnectionPatch
from skimage.feature import SIFT, match_descriptors
from skimage.color import rgb2gray, rgba2rgb
from skimage.transform import resize, ProjectiveTransform, SimilarityTransform, warp
from skimage import measure
from skimage import io
from skimage.transform import AffineTransform
from skimage.measure import ransac
from skimage.feature import match_descriptors, plot_matches, SIFT
from scipy.spatial.distance import cdist
img1 = io.imread('Rainier1.png')
img2 = io.imread('Rainier2.png')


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

def plot_matches(dst, src):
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


def affine_matrix(dst, src):
    n = dst.shape[0]
    A = np.zeros((2*n, 6))
    b = np.zeros((2*n, 1))
    x = 0
    for i in range(n):
        A[x] = [src[i][0], src[i][1], 1, 0, 0, 0]
        A[x+1] = [0, 0, 0, src[i][0], src[i][1], 1]
        b[x] = dst[i][0]
        b[x+1] = dst[i][1]
        x = x + 2
    # A.T Ax = A.T b
    x = np.linalg.solve(A.T @ A, A.T @ b)
    x = x.flatten()
    af_m = np.array([[0.0,0,0],
                     [0,0,0],
                     [0,0,1]])
    af_m[0] = x[:3]
    af_m[1] = x[3:]
    return af_m


def projective_matrix(dst,src): 
    n = dst.shape[0]
    A = np.zeros((2*n, 8))
    b = np.zeros((2*n, 1)) 
    x = 0
    for i in range(n):
        A[x] = [src[i][0], src[i][1], 1, 0, 0, 0, -src[i][0]*dst[i][0], -src[i][1]*dst[i][0]]
        A[x+1] = [0, 0, 0, src[i][0], src[i][1], 1, -src[i][0]*dst[i][1], -src[i][1]*dst[i][1]]
        b[x] = dst[i][0]
        b[x+1] = dst[i][1]
        x = x + 2 
    # A.T Ax = A.T b
    x = np.linalg.solve(A.T @ A, A.T @ b)
    x = x.flatten()
    pj_m = np.array([[0.0,0,0],
                     [0,0,0],
                     [0,0,1]])
    pj_m[0] = x[:3]
    pj_m[1] = x[3:6]
    pj_m[2][:2] = x[6:]
    return pj_m
      
def apply_transform(src, maybe_model):
    
    # we must make our src be a 3x1, so we can dot product it with our maybe_model
    ones = np.ones((src.shape[0], 1))
    # we convert it to homogeneous coordinates
    src_pts_homogeneous = np.hstack([src, ones])
    
    transformed_pts = np.dot(src_pts_homogeneous, maybe_model.T)
    transformed_pts_cartesian = transformed_pts[:, :2] / transformed_pts[:, [2]]
    
    return transformed_pts_cartesian


def ransac_affine(dst, src, min_data, max_iter, error_dist, num_close, model):
    best_fit = None
    best_err = np.inf
    cur_iter = 0
    # iterations begin
    while(cur_iter < max_iter):  
        
        # create random indices for source and destination image
        r_indices = np.random.choice(src.shape[0], min_data, replace=False)
        maybe_inlier_src = src[r_indices]
        maybe_inlier_dst = dst[r_indices]
        
        
        # here we check if we are doing an affine model or a projective model
        if(model == 'affine'):
            maybe_model= affine_matrix(maybe_inlier_dst, maybe_inlier_src)
        elif(model == 'projective'):
            maybe_model = projective_matrix(maybe_inlier_dst, maybe_inlier_src)
        confirmed_inliers = []
        
        
        transformed_src = apply_transform(src, maybe_model)
        # i am using euclidean to measure our error
        error = cdist(transformed_src, dst, "euclidean")

        # a god given method to return indices of the errors that are above our error threshold 
        confirmed_inliers = np.where(error < error_dist)[0]

        # here we check if the number of inliners is greater than our threshold, num_close
        if len(confirmed_inliers) > num_close:
            confirmed_inliers_src = src[confirmed_inliers]
            confirmed_inliers_dst = dst[confirmed_inliers]

            if(model == 'affine'):
                better_model = affine_matrix(confirmed_inliers_src, confirmed_inliers_dst)
            elif(model == 'projective'):
                better_model = projective_matrix(confirmed_inliers_src, confirmed_inliers_dst)
            better_model_transformed_src = apply_transform(confirmed_inliers_src, better_model)
            
            # taking the mean, as we want one single number
            this_err = np.mean(cdist(better_model_transformed_src, dst, "euclidean"))
            
            if this_err < best_err:
                best_fit = better_model
                best_err = this_err
                best_dst = confirmed_inliers_dst
                best_src = confirmed_inliers_src

                
        cur_iter = cur_iter + 1 
    return best_fit, best_dst, best_src

      
        
def main():
    global img1
    global img2
    
    while(True):
        try:
            img_name = input('Input the source image filename (i.e. image.jpg): ')
            img1 = io.imread(img_name)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
            
    while(True):
        try:
            img_name = input('Input the destination image filename (i.e. image.jpg): ')
            img2 = io.imread(img_name)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
    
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
    dst = keypoints1[indices1]
    src = keypoints2[indices2]
    
    min_data = input('Input an integer that represents the min number of data points: ')
    max_iter = input('Input an integer that represents the max iterations of our RANSAC algorithm: ')
    error_dist = input('Input an integer that represents the threshold to cut off data points as inliers: ')
    num_close = input('Input an integer that represents the number of data points needed to count as a model fit: ')
    model = input('Input whether or not you want to use the (affine) or (projective) models(do not capitalize): ')
    
    # example of this would be (dst, src, 5, 100, 5, 15, 'affine')
    best_fit, best_dst, best_src = ransac_affine(dst, src, int(min_data), int(max_iter), int(error_dist), int(num_close), model)
    print(best_fit)
    
    # brute force method
    plot_matches(dst, src)
    
    # ransac method
    plot_matches(best_dst, best_src)

main()
