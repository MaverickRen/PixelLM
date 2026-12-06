import argparse
import os
import sys
import time
import traceback

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from transformers import AutoTokenizer, BitsAndBytesConfig, CLIPImageProcessor

from chat import parse_args, preprocess
from eval_metrics import IoUMeter
from model.PixelLM import PixelLMForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_TOKEN)
import json

# ---- our own options (everything else goes to chat.py's parser) ----
own = argparse.ArgumentParser()
own.add_argument("--run_name", default="run")
own.add_argument("--max_examples", type=int, default=20, help="number of images")
own.add_argument("--questions_per_image", type=int, default=1)
own.add_argument("--val_json", default=os.path.join("dataset", "muse_val.json"))
own_args, rest = own.parse_known_args(sys.argv[1:])
args = parse_args(rest)

if not args.pad_train_clip_images:
    sys.exit("Please include --pad_train_clip_images")
if args.precision == "fp16" and not (args.load_in_4bit or args.load_in_8bit):
    sys.exit("On Windows use fp16 together with --load_in_4bit")

# ---- load model (same steps as chat.py) ----
tokenizer = AutoTokenizer.from_pretrained(
    args.version, cache_dir=None, model_max_length=args.model_max_length,
    padding_side="right", use_fast=False)
tokenizer.pad_token = tokenizer.unk_token
if args.seg_token_num * args.image_feature_scale_num == 1:
    tokenizer.add_tokens("[SEG]")
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
else:
    new_tokens = ["[SEG{}]".format(i) for i in range(args.seg_token_num * args.image_feature_scale_num)]
    tokenizer.add_tokens(new_tokens)
    args.seg_token_idx = [tokenizer(t, add_special_tokens=False).input_ids[0] for t in new_tokens]

torch_dtype = torch.float32
if args.precision == "bf16":
    torch_dtype = torch.bfloat16
elif args.precision == "fp16":
    torch_dtype = torch.half
kwargs = {
    "torch_dtype": torch_dtype,
    "seg_token_num": args.seg_token_num,
    "image_feature_scale_num": args.image_feature_scale_num,
    "pad_train_clip_images": args.pad_train_clip_images,
    "resize_vision_tower": args.resize_vision_tower,
    "resize_vision_tower_size": args.resize_vision_tower_size,
    "vision_tower_for_mask": args.vision_tower_for_mask,
    "separate_mm_projector": args.separate_mm_projector,
}
if args.load_in_4bit:
    kwargs.update({
        "torch_dtype": torch.half,
        "load_in_4bit": True,
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
            llm_int8_skip_modules=["visual_model"]),
    })
elif args.load_in_8bit:
    kwargs.update({
        "torch_dtype": torch.half,
        "quantization_config": BitsAndBytesConfig(
            llm_int8_skip_modules=["visual_model"], load_in_8bit=True),
    })

model = PixelLMForCausalLM.from_pretrained(
    args.version, low_cpu_mem_usage=True, vision_tower=args.vision_tower,
    seg_token_idx=args.seg_token_idx, **kwargs)
model.config.eos_token_id = tokenizer.eos_token_id
model.config.bos_token_id = tokenizer.bos_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.get_model().initialize_vision_modules(model.get_model().config)
vision_tower = model.get_model().get_vision_tower()
vision_tower.to(dtype=torch_dtype)
if args.precision == "bf16":
    model = model.bfloat16().cuda()
elif args.precision == "fp32":
    model = model.float().cuda()
vision_tower = model.get_model().get_vision_tower()
vision_tower.to(device=args.local_rank)

clip_image_processor = (
    CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    if args.preprocessor_config == ""
    else CLIPImageProcessor.from_pretrained(args.preprocessor_config))
transform = ResizeLongestSide(args.image_size)
transform_clip = ResizeLongestSide(clip_image_processor.size["shortest_edge"])
model.eval()


# ---- helpers ----
def to_dtype(t):
    if args.precision == "bf16":
        return t.bfloat16()
    if args.precision == "fp16":
        return t.half()
    return t.float()


def poly_to_mask(seg, h, w):
    m = np.zeros((h, w), dtype=np.uint8)
    if isinstance(seg, list):
        for poly in seg:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def image_path_for(entry):
    url = entry["coco_url"]
    split = "train2017" if "train2017" in url else "val2017"
    return os.path.join("dataset", "refer_seg", "images", "mscoco", "images",
                        split, url.split("/")[-1])


def overlay(img, m, color):
    out = img.copy()
    out[m] = (0.5 * img[m] + 0.5 * np.array(color)).astype(np.uint8)
    return out


def fit(img, height=400):
    s = height / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), height))


# ---- main loop ----
data = json.load(open(own_args.val_json))
meter = IoUMeter()
vis_dir = os.path.join(args.vis_save_path, "eval_" + own_args.run_name)
os.makedirs(vis_dir, exist_ok=True)
n_done, n_failed, start = 0, 0, time.time()

for entry in data[: own_args.max_examples]:
    path = image_path_for(entry)
    if not os.path.exists(path):
        print("SKIP (image not found):", path)
        continue
    image_np = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    h, w = image_np.shape[:2]

    image_clip = transform_clip.apply_image(image_np)
    clip_resize = [image_clip.shape[:2]]
    image_clip = preprocess(
        torch.from_numpy(image_clip).permute(2, 0, 1).contiguous(),
        img_size=clip_image_processor.size["shortest_edge"])
    image_clip = to_dtype(image_clip.unsqueeze(0).cuda())
    image = transform.apply_image(image_np)
    resize_list = [image.shape[:2]]
    image = to_dtype(preprocess(
        torch.from_numpy(image).permute(2, 0, 1).contiguous()).unsqueeze(0).cuda())

    for qi in range(min(own_args.questions_per_image, len(entry["questions"]))):
        question = entry["questions"][qi].strip()
        try:
            conv = conversation_lib.conv_templates[args.conv_type].copy()
            conv.messages = []
            prompt = DEFAULT_IMAGE_TOKEN + "\n" + question
            prompt = prompt.replace(
                DEFAULT_IMAGE_TOKEN,
                DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
            conv.append_message(conv.roles[0], prompt)
            conv.append_message(conv.roles[1], "")
            input_ids = tokenizer_image_token(
                conv.get_prompt(), tokenizer, return_tensors="pt").unsqueeze(0).cuda()

            _, pred_masks, _, _ = model.evaluate(
                image_clip, image, input_ids, resize_list,
                clip_resize_list=clip_resize, original_size_list=[(h, w)],
                max_new_tokens=256, tokenizer=tokenizer)

            pred = np.zeros((h, w), dtype=bool)
            n_pred = 0
            if len(pred_masks) > 0 and pred_masks[0].shape[0] > 0:
                pm = pred_masks[0].float().detach().cpu().numpy() > 0
                n_pred = pm.shape[0]
                pred = pm.any(axis=0)
                if pred.shape != (h, w):
                    pred = cv2.resize(pred.astype(np.uint8), (w, h)).astype(bool)

            gt_anns = entry["answers"][qi]
            gt = np.zeros((h, w), dtype=bool)
            for ann in gt_anns:
                gt |= poly_to_mask(ann["segmentation"], h, w)

            meter.add(pred, gt)
            n_done += 1
            print("[{}] IoU={:.3f} | masks predicted={} | true objects={} | {}".format(
                n_done, meter.ious[-1], n_pred, len(gt_anns), question[:60]))

            if n_done <= 6:
                panel = np.hstack([fit(image_np),
                                   fit(overlay(image_np, gt, (0, 255, 0))),
                                   fit(overlay(image_np, pred, (255, 0, 0)))])
                cv2.imwrite(os.path.join(vis_dir, "example_{}.jpg".format(n_done)),
                            cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        except Exception as ex:
            n_failed += 1
            print("FAILED on question:", question[:60], "|", ex)
            if n_failed == 1:
                traceback.print_exc()
            torch.cuda.empty_cache()

giou, ciou, n = meter.report()
print("\n===== {} =====".format(own_args.run_name))
print("examples scored: {} (failed: {})".format(n, n_failed))
print("gIoU: {:.4f}   cIoU: {:.4f}".format(giou, ciou))
print("time: {:.1f} min".format((time.time() - start) / 60))
meter.save("results_{}.json".format(own_args.run_name), own_args.run_name)
print("saved results_{}.json".format(own_args.run_name))