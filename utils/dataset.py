import json
import os
import torch
import pandas as pd
from monai.transforms import (Compose, NormalizeIntensityd,RandZoomd,
                              Resized, ToTensord, LoadImaged, EnsureChannelFirstd)
from torch.utils.data import  Dataset
from transformers import AutoTokenizer


class QaTa(Dataset):

    def __init__(self, csv_path=None, root_path=None, tokenizer=None, mode="train", image_size=[224, 224]):

        super(QaTa, self).__init__()

        self.mode = mode

        with open(csv_path, 'r') as f:
            self.data = pd.read_csv(f)
        self.image_list = list(self.data['filename'])
        self.caption_list = list(self.data['description'])

        # if mode == 'train':
        #     self.image_list = self.image_list[:int(0.8*len(self.image_list))]
        #     self.caption_list = self.caption_list[:int(0.8*len(self.caption_list))]
        # elif mode == 'valid':
        #     self.image_list = self.image_list[int(0.8*len(self.image_list)):]
        #     self.caption_list = self.caption_list[int(0.8*len(self.caption_list)):]
        # else:
        #     pass   # for mode is 'test'

        self.root_path = root_path
        self.image_size = image_size

        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedVLP-CXR-BERT-specialized",
                                                       trust_remote_code=True)

    def __len__(self):

        return len(self.image_list)

    def __getitem__(self, idx):

        trans = self.transform(self.image_size)

        image = os.path.join(self.root_path, 'image', 'pngs', self.image_list[idx])
        gt = os.path.join(self.root_path, 'gt', 'pngs', self.image_list[idx])

        caption = self.caption_list[idx]

        token_output = self.tokenizer.encode_plus(caption, padding='max_length',
                                                  max_length=24,
                                                  truncation=True,
                                                  return_attention_mask=True,
                                                  return_tensors='pt')
        token, mask = token_output['input_ids'], token_output['attention_mask']

        data = {'image': image, 'gt': gt, 'token': token, 'mask': mask}
        data = trans(data)
        image, gt, token, mask = data['image'], data['gt'], data['token'], data['mask']
        unique_vals = torch.unique(gt).cpu().tolist()
        allowed = [0, 255, False, True]
        if any(val not in allowed for val in unique_vals):
            print("[QaTa] unique_vals in gt:",unique_vals)
            pass
        if gt.dtype == torch.bool:
            gt = gt.int()
        elif gt.max() > 1:
            gt = torch.where(gt == 255, 1, 0)  # 将所有非255的变为0，255是前景
        else:
            gt = gt.int()

        if gt.ndim == 4 and gt.shape[1] == 3:
            gt = gt[:, 0, :, :].unsqueeze(1)  # [B,3,H,W] -> [B,1,H,W]
        elif gt.ndim == 3 and gt.shape[0] == 3:
            gt = gt[0, :, :].unsqueeze(0)  # [3,H,W] -> [1,H,W]

        # gt = torch.where(gt==255,1,0)
        text = {'input_ids': token.squeeze(dim=0), 'attention_mask': mask.squeeze(dim=0)}

        return ([image, text, gt], gt)

    def transform(self, image_size=[224, 224]):

        if self.mode == 'train':  # for training mode
            trans = Compose([
                LoadImaged(["image", "gt"], reader='PILReader'),
                EnsureChannelFirstd(["image", "gt"]),
                # RandZoomd(['image', 'gt'], min_zoom=0.95, max_zoom=1.2, mode=["bicubic", "nearest"], prob=0.1),
                # Resized(["image"], spatial_size=image_size, mode='bicubic'),
                # Resized(["gt"], spatial_size=image_size, mode='nearest'),
                NormalizeIntensityd(['image'], channel_wise=True),  # z-score
                ToTensord(["image", "gt", "token", "mask"]),
            ])

        else:  # for valid and test mode: remove random zoom
            trans = Compose([
                LoadImaged(["image", "gt"], reader='PILReader'),
                EnsureChannelFirstd(["image", "gt"]),
                # Resized(["image"], spatial_size=image_size, mode='bicubic'),
                # Resized(["gt"], spatial_size=image_size, mode='nearest'),
                NormalizeIntensityd(['image'], channel_wise=True),
                ToTensord(["image", "gt", "token", "mask"]),
            ])

        return trans
       

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds_train = QaTa(csv_path="../data/CT_MRI_DATA/Source/prompt/train.csv",
                    root_path="../data/CT_MRI_DATA/Source/train",
                    image_size=[224,224],mode="train")

    info, gt = ds_train[60]
    image=info[0]

    print("image:",image.shape)
    print("gt:",gt.shape)

    print("Image min:", image.min().item())
    print("Image max:", image.max().item())
    print("Image dtype:", image.dtype)

    print("GT unique values:", torch.unique(gt))
    print("GT dtype:", gt.dtype)
    print("Counts:", [(val.item(), (gt == val).sum().item()) for val in torch.unique(gt)])

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("image")
    plt.imshow(image[0], cmap='viridis')

    plt.subplot(1, 3, 2)
    plt.title("gt")
    gt=gt[0]
    gt=torch.where(gt==1,255,0)
    plt.imshow(gt, cmap="gray")  # [224,224]
    plt.colorbar()

    # plt.show()
    plt.savefig("temp.png")

    # import torch
    # import matplotlib.pyplot as plt
    # import matplotlib
    # matplotlib.use("TkAgg")
    #
    # plt.imshow(image.numpy())  # 使用Matplotlib显示NumPy数组
    # plt.show()  # 显示图像
