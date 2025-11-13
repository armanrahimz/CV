import numpy as np
import skimage.io as io
import skimage.color as color
from skimage import transform
import matplotlib.pyplot as plt


def rgbtohsv(img, hmod, smod, vmod):
    if (img.ndim == 3 and img.shape[2] == 4):
        img = color.rgba2rgb(img)
     
    img = abs(img/255.0)
    
    v = np.max(img, axis=2)
    c = v - (np.min(img, axis=2))
    
    s = np.zeros_like(v)
    s[v != 0] = c[v != 0]/v[v != 0]
    s[v == 0] = 0

    h = np.zeros_like(v) 
    h[c == 0] = 0
    h[(v == img[:, :, 0]) & (c != 0)] = ((img[:, :, 1][(v == img[:, :, 0]) & (c != 0)] - img[:, :, 2][(v == img[:, :, 0]) & (c != 0)]) / c[(v == img[:, :, 0]) & (c != 0)]) % 6
    h[(v == img[:, :, 1]) & (c != 0)] = ((img[:, :, 2][(v == img[:, :, 1]) & (c != 0)] - img[:, :, 0][(v == img[:, :, 1]) & (c != 0)]) / c[(v == img[:, :, 1]) & (c != 0)]) + 2
    h[(v == img[:, :, 2]) & (c != 0)] = ((img[:, :, 0][(v == img[:, :, 2]) & (c != 0)] - img[:, :, 1][(v == img[:, :, 2]) & (c != 0)]) / c[(v == img[:, :, 2]) & (c != 0)]) + 4

    h = ((h+float(hmod)) / 6.0) #I am normalizing h with this as this specific implementation wants h to land between 0, and 1 (NOT 0 and 360.)
    s = (s+float(smod))
    v = (v+float(vmod))
    h[h != 6] = h[h != 6] % 6.0
    s[s != 1] = s[s !=1] % 1.0
    v[v != 1] = v[v !=1] % 1.0
    
    print(h)
        
    img_hsv = np.stack(((h), (s), (v)), axis = 2)
    io.imshow(hsvtorgb(img_hsv))
    plt.show()

def hsvtorgb(img_hsv):
    #img_hsv = color.rgb2hsv(img)
    
    h = img_hsv[:, :, 0]
    s = img_hsv[:, :, 1]
    v = img_hsv[:, :, 2]
    
    c = s * v
    h = h * 6.0
    x = c * (1 - np.abs(h%2-1))
    m = v - c
    
    
    r = np.zeros_like(img_hsv[:, :, 0])
    g = np.zeros_like(img_hsv[:, :, 1])
    b = np.zeros_like(img_hsv[:, :, 2])
    
    r[(h >= 0) & (h < 1)] = c[(h >= 0) & (h < 1)] + m[(h >= 0) & (h < 1)]
    g[(h >= 0) & (h < 1)] = x[(h >= 0) & (h < 1)] + m[(h >= 0) & (h < 1)]
    b[(h >= 0) & (h < 1)] = 0 + m[(h >= 0) & (h < 1)]
    
    r[(h >= 1) & (h < 2)] = x[(h >= 1) & (h < 2)] + m[(h >= 1) & (h < 2)]
    g[(h >= 1) & (h < 2)] = c[(h >= 1) & (h < 2)] + m[(h >= 1) & (h < 2)]
    b[(h >= 1) & (h < 2)] = 0 + m[(h >= 1) & (h < 2)]

    r[(h >= 2) & (h < 3)] = 0 + m[(h >= 2) & (h < 3)]
    g[(h >= 2) & (h < 3)] = c[(h >= 2) & (h < 3)] + m[(h >= 2) & (h < 3)]
    b[(h >= 2) & (h < 3)] = x[(h >= 2) & (h < 3)] + m[(h >= 2) & (h < 3)]   
    
    r[(h >= 3) & (h < 4)] = 0 + m[(h >= 3) & (h < 4)]
    g[(h >= 3) & (h < 4)] = x[(h >= 3) & (h < 4)] + m[(h >= 3) & (h < 4)]
    b[(h >= 3) & (h < 4)] = c[(h >= 3) & (h < 4)] + m[(h >= 3) & (h < 4)]
    
    r[(h >= 4) & (h < 5)] = x[(h >= 4) & (h < 5)] + m[(h >= 4) & (h < 5)]
    g[(h >= 4) & (h < 5)] = 0 + m[(h >= 4) & (h < 5)]
    b[(h >= 4) & (h < 5)] = c[(h >= 4) & (h < 5)] + m[(h >= 4) & (h < 5)]
    
    r[(h >= 5) & (h < 6)] = c[(h >= 5) & (h < 6)] + m[(h >= 5) & (h < 6)]
    g[(h >= 5) & (h < 6)] = 0 + m[(h >= 5) & (h < 6)]
    b[(h >= 5) & (h < 6)] = x[(h >= 5) & (h < 6)] + m[(h >= 5) & (h < 6)]
    
    return(np.stack((r, g, b), axis = 2))
    
    #io.imshow(img_rgb)
    #plt.show()

    
def main():
    while True:
        try:
            img_name = input('Input the image filename (i.e. image.jpg): ')
            img = io.imread(img_name)
            break
        except FileNotFoundError:
            print("Not a valid filename. Try again.")
    
    tempinput = input('Input a value [0, 1] to modify the saturation: ')
    
    if(float(tempinput) <= 1 and float(tempinput) >= 0):
        saturationmod = float(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit()
     
    tempinput = input('Input a value [0, 1] to modify the value: ')   
    
    if(float(tempinput) <= 1 and float(tempinput) >= 0):
        valuemod = float(tempinput)
    else:
        print('Input is not within bounds. Exiting program.')
        exit() 
    
    tempinput = input('Input a value [0, 360] to modify the hue: ')       
            
    if(float(tempinput) <= 360 and float(tempinput) >= 0):
        huemod = float(tempinput)/60
    else:
        print('Input is not within bounds. Exiting program.')
        exit()
        
    #doesthiswork(img)
    rgbtohsv(img, huemod, saturationmod, valuemod)
    
main()
