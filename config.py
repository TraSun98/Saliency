import math

#########################################################################
# MODEL PARAMETERS														#
#########################################################################
# batch size
b_s = 10
# number of rows of input images
shape_r = 480
# number of cols of input images
shape_c = 640
# number of rows of predicted maps
shape_r_gt = int(math.ceil(shape_r / 8))
# number of cols of predicted maps
shape_c_gt = int(math.ceil(shape_c / 8))
# number of epochs
nb_epoch = 5

#########################################################################
# TRAINING SETTINGS										            	#
#########################################################################
# path of training images
imgs_train_path = 'archive/images/images/train/'
# path of training maps
maps_train_path = 'archive/maps/train/'
# number of training images
nb_imgs_train = 10000
# path of validation images
imgs_val_path = 'archive/images/images/val/'
# path of validation maps
maps_val_path = 'archive/maps/val/'
# number of validation images
nb_imgs_val = 5000
