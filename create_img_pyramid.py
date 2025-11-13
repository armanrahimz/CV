import numpy as np
import skimage.io as io
import skimage.color as color
from skimage import transform
from numpy.lib import stride_tricks
import matplotlib.pyplot as plt

def create_pyramid(img, height):
    v = 256
    height = 4
    img_resized = img
    for x in range(height-1):
        #using the inbuilt function, as my resize function is not finished
        img_resized = transform.resize(img_resized, (img_resized.shape[0] // 2, img_resized.shape[1] // 2))
        img_resized_uint8 = (img_resized * 255).astype(np.uint8) if img_resized.dtype == np.float64 else img_resized
        io.imshow(img_resized_uint8)
        name = 'img_' + str(2**(x+1)) + 'x.jpg'
        io.imsave(name, img_resized_uint8)
        print(name)
        plt.show()  

    



def main():
    while True:
        try:
            img = input('Input the image filename that you wish to resize (i.e. image.jpg): ')
            img = io.imread(img)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
    
    
    height = input('Input the height of the pyramid: ')
    create_pyramid(img, int(height))
    
main()