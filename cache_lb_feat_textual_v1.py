import os
import torch
from LanguageBind.languagebind import LanguageBind, to_device, transform_dict, LanguageBindImageTokenizer
from tqdm import tqdm


def cache_languagebind_voc_class_names():
    
    
    device = 'cuda:0'
    device = torch.device(device)
    clip_type = {
        # 'video': 'LanguageBind_Video_FT',  # also LanguageBind_Video
        # 'audio': 'LanguageBind_Audio_FT',  # also LanguageBind_Audio
        # 'thermal': 'LanguageBind_Thermal',
        'image': 'LanguageBind_Image',
        # 'depth': 'LanguageBind_Depth',
    }
    model = LanguageBind(clip_type=clip_type, cache_dir='LanguageBind/cache_dir')
    model = model.to(device)
    model.eval()
    pretrained_ckpt = f'LanguageBind/LanguageBind_Image'
    tokenizer = LanguageBindImageTokenizer.from_pretrained(pretrained_ckpt, cache_dir='./cache_dir/tokenizer_cache_dir')
    modality_transform = {c: transform_dict[c](model.modality_config[c]) for c in clip_type.keys()}
    
    
    voc_classes = ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
    
    prompt_templates = ['a bad photo of a {}.', 'a photo of many {}.', 'a sculpture of a {}.', 'a photo of the hard to see {}.', 'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.', 'a tattoo of a {}.', 'the embroidered {}.', 'a photo of a hard to see {}.', 'a bright photo of a {}.', 'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.', 'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.', 'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.', 'a plastic {}.', 'a photo of the dirty {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.', 'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.', 'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.', 'a photo of a {}.', 'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.', 'a doodle of the {}.', 'a origami {}.', 'a low resolution photo of a {}.', 'the toy {}.', 'a rendition of the {}.', 'a photo of the clean {}.', 'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.', 'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.', 'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.', 'itap of the {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a plushie {}.', 'a photo of the nice {}.', 'a photo of the small {}.', 'a photo of the weird {}.', 'the cartoon {}.', 'art of the {}.', 'a drawing of the {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'the plushie {}.', 'a dark photo of a {}.', 'itap of a {}.', 'graffiti of the {}.', 'a toy {}.', 'itap of my {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'a tattoo of the {}.', 'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.', 'this is the {} in the scene.', 'this is one {} in the scene.']

    text_features = {}
    for t in voc_classes:
        language = [template.format(t) for template in prompt_templates]
        
        inputs = {}
        inputs['language'] = to_device(tokenizer(language, max_length=77, padding='max_length',truncation=True, return_tensors='pt'), device)
        with torch.no_grad():
            embeddings = model(inputs)
            ft  = embeddings['language'].mean(dim=0).cpu()
            ft = ft / ft.norm(p=2, dim=-1, keepdim=True)
            text_features[t] = ft
        
    save_path = 'Datasets_HSN/VOC2012/text_feats.pkl'
    torch.save(text_features, save_path)



def cache_languagebind_voc_bg_class_names():
    
    fg_emds = torch.load('Datasets_HSN/VOC2012/text_feats.pkl')
    
    device = 'cuda:0'
    device = torch.device(device)
    clip_type = {
        # 'video': 'LanguageBind_Video_FT',  # also LanguageBind_Video
        # 'audio': 'LanguageBind_Audio_FT',  # also LanguageBind_Audio
        # 'thermal': 'LanguageBind_Thermal',
        'image': 'LanguageBind_Image',
        # 'depth': 'LanguageBind_Depth',
    }
    model = LanguageBind(clip_type=clip_type, cache_dir='LanguageBind/cache_dir')
    model = model.to(device)
    model.eval()
    pretrained_ckpt = f'LanguageBind/LanguageBind_Image'
    tokenizer = LanguageBindImageTokenizer.from_pretrained(pretrained_ckpt, cache_dir='./cache_dir/tokenizer_cache_dir')
    modality_transform = {c: transform_dict[c](model.modality_config[c]) for c in clip_type.keys()}
    
    
    voc_classes = ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
    
    bg_json = "data/pascal_possible_bg_names.json"
    import json
    with open(bg_json, 'r') as f:
        _bg_classes = json.load(f)
    
    prompt_templates = ['a bad photo of a {}.', 'a photo of many {}.', 'a sculpture of a {}.', 'a photo of the hard to see {}.', 'a low resolution photo of the {}.', 'a rendering of a {}.', 'graffiti of a {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.', 'a tattoo of a {}.', 'the embroidered {}.', 'a photo of a hard to see {}.', 'a bright photo of a {}.', 'a photo of a clean {}.', 'a photo of a dirty {}.', 'a dark photo of the {}.', 'a drawing of a {}.', 'a photo of my {}.', 'the plastic {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a painting of the {}.', 'a painting of a {}.', 'a pixelated photo of the {}.', 'a sculpture of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.', 'a plastic {}.', 'a photo of the dirty {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.', 'a good photo of the {}.', 'a rendering of the {}.', 'a {} in a video game.', 'a photo of one {}.', 'a doodle of a {}.', 'a close-up photo of the {}.', 'a photo of a {}.', 'the origami {}.', 'the {} in a video game.', 'a sketch of a {}.', 'a doodle of the {}.', 'a origami {}.', 'a low resolution photo of a {}.', 'the toy {}.', 'a rendition of the {}.', 'a photo of the clean {}.', 'a photo of a large {}.', 'a rendition of a {}.', 'a photo of a nice {}.', 'a photo of a weird {}.', 'a blurry photo of a {}.', 'a cartoon {}.', 'art of a {}.', 'a sketch of the {}.', 'a embroidered {}.', 'a pixelated photo of a {}.', 'itap of the {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a plushie {}.', 'a photo of the nice {}.', 'a photo of the small {}.', 'a photo of the weird {}.', 'the cartoon {}.', 'art of the {}.', 'a drawing of the {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'the plushie {}.', 'a dark photo of a {}.', 'itap of a {}.', 'graffiti of the {}.', 'a toy {}.', 'itap of my {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'a tattoo of the {}.', 'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.', 'this is the {} in the scene.', 'this is one {} in the scene.']

    text_features = []
    for t in voc_classes:
        bg_classes = _bg_classes[t]
        bg_embbedings = []
        for bg_class in bg_classes:
            language = [template.format(bg_class) for template in prompt_templates]
            inputs = {}
            inputs['language'] = to_device(tokenizer(language, max_length=77, padding='max_length',truncation=True, return_tensors='pt'), device)
            with torch.no_grad():
                embeddings = model(inputs)
                ft  = embeddings['language'].mean(dim=0).cpu()
                ft = ft / ft.norm(p=2, dim=-1, keepdim=True)
                bg_embbedings.append(ft)
        bg_embbedings = torch.stack(bg_embbedings, dim=0)  # 20 * 768
        fg_emd = fg_emds[t]
        this_class_emb = torch.cat([fg_emd.unsqueeze(0), bg_embbedings], dim=0)
        text_features.append(this_class_emb)
    text_features = torch.stack(text_features, dim=0)
    print(text_features.shape, text_features.min(), text_features.max())   # torch.Size([20, 21, 768]) tensor(-0.1354) tensor(0.6059)
    save_path = 'Datasets_HSN/VOC2012/text_feats_fg_bg.pkl'
    torch.save(text_features, save_path)



def cache_languagebind_voc_fg_bg_description_class_names():
    
    fg_bg_emds = torch.load("Datasets_HSN/VOC2012/text_feats_fg_bg.pkl")
    
    device = 'cuda:0'
    device = torch.device(device)
    clip_type = {
        # 'video': 'LanguageBind_Video_FT',  # also LanguageBind_Video
        # 'audio': 'LanguageBind_Audio_FT',  # also LanguageBind_Audio
        # 'thermal': 'LanguageBind_Thermal',
        'image': 'LanguageBind_Image',
        # 'depth': 'LanguageBind_Depth',
    }
    model = LanguageBind(clip_type=clip_type, cache_dir='LanguageBind/cache_dir')
    model = model.to(device)
    model.eval()
    pretrained_ckpt = f'LanguageBind/LanguageBind_Image'
    tokenizer = LanguageBindImageTokenizer.from_pretrained(pretrained_ckpt, cache_dir='LanguageBind/cache_dir/tokenizer_cache_dir')
    modality_transform = {c: transform_dict[c](model.modality_config[c]) for c in clip_type.keys()}
    
    
    voc_classes = ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
    
    description_json = "data/pascal_description.json"
    import json
    with open(description_json, 'r') as f:
        descriptions = json.load(f)
    
    description_embbedings = []
    for t in voc_classes:
        description = descriptions[t]
        inputs = {}
        inputs['language'] = to_device(tokenizer(description, max_length=77, padding='max_length',truncation=True, return_tensors='pt'), device)
        with torch.no_grad():
            embeddings = model(inputs)
            ft  = embeddings['language'].cpu()
            description_embbedings.append(ft)
    description_embbedings = torch.stack(description_embbedings, dim=0)  # 20 *10* 768
    print(description_embbedings.shape, description_embbedings.min(), description_embbedings.max())   # torch.Size([20, 10, 768]) tensor(-0.1354) tensor(0.6059)
    # save_path = 'Datasets_HSN/VOC2012/text_feats_fg_bg.pkl'
    # torch.save(text_features, save_path)
    _all = torch.cat([fg_bg_emds, description_embbedings], dim=1)
    print(_all.shape, _all.min(), _all.max())   # torch.Size([20, 31, 768]) tensor(-0.1354) tensor(0.6059)
    save_path = 'Datasets_HSN/VOC2012/text_feats_fg_bg_description.pkl'
    torch.save(_all, save_path)





if __name__ == '__main__':
    # cache_languagebind_voc_images()
    # _save_path = 'Datasets_HSN/VOC2012/feats.pkl'
    # _all  = torch.load(_save_path)
    # for k, v in _all.items():
    #     print(k, v.shape, v.min(), v.max())

    import numpy as np
    import os

    
    # cache_languagebind_voc_bg_class_names()
    cache_languagebind_voc_fg_bg_description_class_names()
    pass
