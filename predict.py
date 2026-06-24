import cv2
image=cv2.imread('trump.jpg')
cv2.imshow('image',image)
cv2.waitKey(0)
cv2.destroyAllWindows()

greyscale_image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
cv2.imshow('greyscale_image',greyscale_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

small_image=cv2.resize(greyscale_image,(600,600))
# cv2.imshow('small_image',small_image)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

edges_x=cv2.Sobel(small_image,cv2.CV_64F,1,0,ksize=3)
edges_y=cv2.Sobel(small_image,cv2.CV_64F,0,1,ksize=3)
print('sobel_edges_x:', edges_x)
print('sobel_edges_y:', edges_y)

# cv2.imshow('edges_x',edges_x)
# cv2.imshow('edges_y',edges_y)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

import numpy as np
sobel_combined=cv2.magnitude(edges_x.astype(np.float32),edges_y.astype(np.float32))
print('sobel_combined:', sobel_combined)
print('sobel_combined:', sobel_combined.dtype, sobel_combined.max())
normalized_image=cv2.normalize(sobel_combined,None,0,255,cv2.NORM_MINMAX)
normalized_image=normalized_image.astype(np.uint8)
cv2.imwrite('edges.png',normalized_image)
cv2.imshow('sobel_combined',normalized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()