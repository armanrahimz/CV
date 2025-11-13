import numpy as np
import skimage.io as io
import skimage.color as color
from skimage import transform
from numpy.lib import stride_tricks
import matplotlib.pyplot as plt
from afr9564_assignment1 import rgbtohsv
from afr9564_assignment1 import hsvtorgb


def randomcrop(img, size):
    if (img.ndim == 3 and img.shape[2] == 4):
        img = color.rgba2rgb(img)
        
    width = img.shape[1]    
    height = img.shape[0]
    
    x_rand = np.random.randint(size/2, width-(size/2))
    y_rand = np.random.randint(size/2, height-(size/2))
    
    x_end = int(x_rand + size/2)
    x_start = int(x_rand - size/2)
    
    y_start = int(y_rand - size/2)
    y_end = int(y_rand + size/2)
    
    print("y end = ", y_end, ", y start = ", y_start, ", y center = ", y_rand)
    print("x end = ", x_end, ", x start = ", x_start, ", x center = ", x_rand)

    img_crop = img[y_start:y_end, x_start:x_end]
    
    io.imshow(img_crop)
    plt.show()
    
    
    
def extract_patch(img, num_patches):
    if (img.ndim == 3 and img.shape[2] == 4):
        img = color.rgba2rgb(img)
        
    print(img)
    side = img.shape[1]
    size = int(side/num_patches)
    #print(size)
    shape = [side // size, side // size] + [size, size, img.shape[2]]
    strides = [size * s for s in img.strides[:2]] + list(img.strides)
    #print(shape)
    #print(strides)
    patches = stride_tricks.as_strided(img, shape=shape, strides=strides)



def color_jitter(img_crop, hue, saturation, value):
    hue_rand = np.random.randint(hue)
    sat_rand = np.random.rand()
    if(sat_rand > saturation):
        sat_rand = saturation
    val_rand = np.random.rand()
    if(val_rand > value):
        val_rand = value
    
    img_hsv = rgbtohsv(img_crop, hue_rand, sat_rand, val_rand)
    mod_img = hsvtorgb(img_hsv)
    io.imshow(mod_img)
    plt.show()


def resize_img(img, factor):
    w_old = img.shape[1]    
    h_old = img.shape[0]
    w_new = int(w_old * factor)
    h_new = int(h_old * factor)
  
    #test = np.array([[1,2,3,4],
    #                [4,5,6,7],
    #                [8,9,10,11],
    #                [12,13,14,15]], np.int32)
    
    #test_scaled = np.zeros((int(test.shape[0] * factor), int(test.shape[1] * factor)))
    
    img_scaled = np.zeros(((h_new), (w_new), 3))    

    #find some way to fill the new img_scaled array, where the indices of img are mapped to img_scaled indices/factor to utilize integers dropping decimals to get all indices
    #img_scaled = img[((min(int(w_new * factor), w_old-1)), (min(int(h_new * factor), h_old -1))), 3]
        
   # io.imshow(resize_img)
   # plt.show()    


        
def main():
    while True:
        try:
            img_name_c = input('Input the image filename that you wish to random crop (i.e. image.jpg): ')
            img_crop = io.imread(img_name_c)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
    
    
    #factor = input('Input the factor you wish to scale the image by: ')
    #RESIZE IMAGE FUNCTION CALL
    #resize_img(img_crop, float(factor))
    
    width = img_crop.shape[1]    
    height = img_crop.shape[0]
    mins = min(width, height)
    tempinput = input("Enter the size of the crop you want to make: ")
    
    if(int(tempinput) <= mins and int(tempinput) > 0):
        size = int(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit()
        
    
    #CROP IMAGE FUNCTION CALL
    randomcrop(img_crop, size)
    
    while True:
        try:
            img_name_p = input('Input the image filename that you wish patch extract (i.e. image.jpg): ')
            img_patch = io.imread(img_name_p)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
    
    
    num_patches = input("Enter the number of patches you want to extract: ")
    #EXTRACT PATCH FUNCTION CALL
    extract_patch(img_patch, int(num_patches))
    
    tempinput = input('Input a value [0, 1] to act as the upper-bound of our saturation jitter: ')
    
    if(float(tempinput) <= 1 and float(tempinput) >= 0):
        saturationmax = float(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit()
     
    tempinput = input('Input a value [0, 1] to act as the upper-bound of our value jitter: ')   
    
    if(float(tempinput) <= 1 and float(tempinput) >= 0):
        valuemax = float(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit() 
    
    tempinput = input('Input a value [0, 360] to to act as the upper-bound of our hue jitter: ')       
            
    if(float(tempinput) <= 360 and float(tempinput) >= 0):
        huemax = float(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit()
    
    #JITTER FUNCTION CALL
    color_jitter(img_crop, huemax, saturationmax, valuemax)

main()
