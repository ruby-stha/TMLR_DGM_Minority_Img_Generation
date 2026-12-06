import os
import sys
import numpy as np
import torch
from PIL import Image

if len(sys.argv) < 2:
    sys.exit("pass one or more folders holding the .npz samples")
data_paths = [os.path.join(path, "") for path in sys.argv[1:]]
# The output names are deterministic, so a second run would silently overwrite or mix with the first.
for path in data_paths:
    if os.path.exists(path + "images"):
        sys.exit(f"{path}images already exists, refusing to overwrite")


def save_individual_images(images, color_labels, shape_labels, color2_labels=None, shape2_labels=None, 
                            num_images=100, output_dir='images', prefix=None):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for i in range(num_images):

        if shape2_labels is None:
            color2_labels = color_labels
            shape2_labels = shape_labels

        digit_folder = os.path.join(output_dir, str(shape2_labels[i].item()))

        if not os.path.exists(digit_folder):
            os.makedirs(digit_folder)
        
        # Convert tensor image to NumPy array
        image = images[i].numpy()  
        image = np.clip(image * 255, 0, 255).astype(np.uint8)

        if image.ndim == 3 and image.shape[0] in [1, 3]:
            image = np.transpose(image, (1, 2, 0))

        if image.shape[-1] == 1:
            image = np.squeeze(image, axis=-1)

        pil_image = Image.fromarray(image)

        color = color_labels[i].item()  
        shape = shape_labels[i].item()  

        color2 = color2_labels[i].item()  
        shape2 = shape2_labels[i].item()  

        image_filename = prefix + f"image_{i}_{shape}_{color}_{shape2}_{color2}.png"

        image_path = os.path.join(digit_folder, image_filename)
        
        pil_image = Image.fromarray(image) 
        pil_image.save(image_path)  

for data_path in data_paths:

    for np_file in os.listdir(data_path):

        if not np_file.endswith(".npz"):
            continue

        cur_path = data_path+np_file

        print("Loading File: {0}".format(cur_path))

        data = np.load(cur_path)

        images = data['arr_0']  
        labels = data['arr_1']  

        shape2_labels, color2_labels = None, None

        if "infer" in data_path:
            labels2 = data['arr_2']
            labels2_tensor = torch.tensor(labels2, dtype=torch.int64)
            labels2_tensor = torch.reshape(labels2_tensor, (-1, 2))
            shape2_labels = labels2_tensor[:, 1]  
            color2_labels = labels2_tensor[:, 0]  

        # Convert to PyTorch tensors
        images_tensor = torch.tensor(images, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
    
        labels_tensor = torch.reshape(labels_tensor, (-1, 2))

        images_tensor = images_tensor / 255.0

        shape_labels = labels_tensor[:, 1]  
        color_labels = labels_tensor[:, 0]  

        output_path = cur_path.split(np_file)[0] + 'images/'

        save_individual_images(images_tensor, 
                                color_labels, shape_labels, 
                                color2_labels, shape2_labels,
                                num_images=len(images_tensor), 
                                output_dir=output_path, 
                                prefix=np_file.split('.')[0])
