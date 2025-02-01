import torch
from languagebind import LanguageBind, to_device, transform_dict, LanguageBindImageTokenizer
import os

if __name__ == '__main__':
    
    device = 'cuda:0'
    device = torch.device(device)
    clip_type = {
      #   'video': 'LanguageBind_Video_FT',  # also LanguageBind_Video
      #   'audio': 'LanguageBind_Audio_FT',  # also LanguageBind_Audio
      #   'thermal': 'LanguageBind_Thermal',
        'image': 'LanguageBind_Image',
      #   'depth': 'LanguageBind_Depth',
    }

    model = LanguageBind(clip_type=clip_type, cache_dir='./cache_dir')
    model = model.to(device)
    model.eval()
    pretrained_ckpt = f'LanguageBind/LanguageBind_Image'
    tokenizer = LanguageBindImageTokenizer.from_pretrained(pretrained_ckpt, cache_dir='./cache_dir/tokenizer_cache_dir')
    modality_transform = {c: transform_dict[c](model.modality_config[c]) for c in clip_type.keys()}

#     image = ['assets/image/0.jpg', 'assets/image/1.jpg']
#     audio = ['assets/audio/0.wav', 'assets/audio/1.wav']
#     video = ['assets/video/0.mp4', 'assets/video/1.mp4']
#     depth = ['assets/depth/0.png', 'assets/depth/1.png']
#     thermal = ['assets/thermal/0.jpg', 'assets/thermal/1.jpg']
#     language = ["Training a parakeet to climb up a ladder.", 'A lion climbing a tree to catch a monkey.']

    imgs_dir = '/4thdd/Projects/CSP_SAM/Datasets_HSN/VOC2012/JPEGImages'
    imgs_path = [os.path.join(imgs_dir, img) for img in os.listdir(imgs_dir)][:10]
    print(imgs_path)
    
    voc_classes = ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
    
    prompt_templates = 'a photo of a {}.'
    language = [prompt_templates.format(voc_class) for voc_class in voc_classes]
    

    inputs = {
        'image': to_device(modality_transform['image'](imgs_path), device),
      #   'video': to_device(modality_transform['video'](video), device),
      #   'audio': to_device(modality_transform['audio'](audio), device),
      #   'depth': to_device(modality_transform['depth'](depth), device),
      #   'thermal': to_device(modality_transform['thermal'](thermal), device),
    }
    inputs['language'] = to_device(tokenizer(language, max_length=77, padding='max_length',
                                             truncation=True, return_tensors='pt'), device)

    with torch.no_grad():
        embeddings = model(inputs)
        
    for k, v in embeddings.items():
        print(k, v.shape,v.min(),v.max(),v.mean())
    # exit()

#     print("Video x Text: \n",
#           torch.softmax(embeddings['video'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy())

    # sim = embeddings['image'] @ embeddings['language'].T
    # print(sim.shape, sim.min(), sim.max(), sim.mean())
    # exit()

    print("Image x Text: \n",
          torch.softmax(embeddings['image'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy())
    



#     print("Depth x Text: \n",
#           torch.softmax(embeddings['depth'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy())
#     print("Audio x Text: \n",
#           torch.softmax(embeddings['audio'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy())
#     print("Thermal x Text: \n",
#           torch.softmax(embeddings['thermal'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy())

#     print("Video x Audio: \n",
#           torch.softmax(embeddings['video'] @ embeddings['audio'].T, dim=-1).detach().cpu().numpy())
#     print("Image x Depth: \n",
#           torch.softmax(embeddings['image'] @ embeddings['depth'].T, dim=-1).detach().cpu().numpy())
#     print("Image x Thermal: \n",
#           torch.softmax(embeddings['image'] @ embeddings['thermal'].T, dim=-1).detach().cpu().numpy())

#     a = torch.softmax(embeddings['image_feat'] @ embeddings['language'].T, dim=-1).detach().cpu().numpy()
    import einops
    
    a = torch.nn.functional.interpolate(embeddings['image_feat'], size=(224, 224), mode='bilinear', align_corners=False)
    
    a = einops.rearrange(a, 'b c h w -> b h w c')
    # b=  torch.softmax(a @ embeddings['language'].T, dim=-1).detach().cpu().numpy()
    b= a @ embeddings['language'].T

    b= torch.softmax(b, dim=-1).detach().cpu().numpy()
    # b = b.detach().cpu().numpy()
      # _min = einops.reduce(vlm_text_similarity, 'b n h w -> b n () ()', reduction='min')
      # _max = einops.reduce(vlm_text_similarity, 'b n h w -> b n () ()', reduction='max')
      # vlm_text_similarity = (vlm_text_similarity - _min) / (_max - _min + 1e-8)
    _min = einops.reduce(b, 'b h w n -> b () () n', reduction='min')
    _max = einops.reduce(b, 'b h w n -> b () () n', reduction='max')
    b = (b - _min) / (_max - _min + 1e-8)
    
    
    b= einops.rearrange(b, 'b h w c -> (b h) (c w)')
    # norm and  vis
    import numpy as np
    b= np.asarray(b*255, dtype=np.uint8)
    b= einops.repeat(b, 'h w -> h w c', c=3)
  
    import cv2
    
    imgs = [cv2.imread(img) for img in imgs_path]
    imgs = [cv2.resize(img, (224, 224)) for img in imgs]
    imgs = einops.rearrange(imgs, 'b h w c -> (b h) w c')
    vis = np.concatenate((imgs, b), axis=1)
    
    vis_path = 'cache_dir/image_text_2.jpg'
    cv2.imwrite(vis_path, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
    


