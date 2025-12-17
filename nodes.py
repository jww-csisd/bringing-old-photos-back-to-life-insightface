import os
import gc
import glob
import warnings

import torch
from torch.utils.data import DataLoader
import torchvision
from PIL import Image
import numpy as np

from .Global import detection as ScratchDetector
from .Global import test as Restorer
from .Global.options.test_options import TestOptions as RestoreOptions

# REPLACED DLIB IMPORTS:
# from .Face_Detection import detect_all_dlib as FaceDetector
# from .Face_Detection import align_warp_back_multiple_dlib as FaceBlender

# NEW INSIGHTFACE-BASED MODULES:
from .Face_Detection import detect_all_insightface as FaceDetector
from .Face_Detection import align_warp_back_multiple_insightface as FaceBlender

import comfy.model_management
import folder_paths


def search_custom_model_dir(dir: str, ext: str):
    models = []
    if os.path.isdir(dir):
        models = glob.glob(dir + os.sep + "**" + os.sep + "*" + ext, recursive=True)
        models = [path[len(dir) + 1:] for path in models]
    return models


def tensor_images_to_numpy(images: torch.Tensor):
    images = images.permute(0, 3, 1, 2)
    np_images = []
    for image in images:
        pil_image = torchvision.transforms.ToPILImage()(image)
        np_image = np.array(pil_image)
        np_images.append(np_image)
    return np_images


UPSCALE_METHODS = {
    "nearest-exact": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "area": Image.Resampling.BOX,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


# ================================================================
# SCRATCH DETECTOR LOADER
# ================================================================

class BOPBTL_LoadScratchMaskModel:
    RETURN_TYPES = ("SCRATCH_MODEL",)
    RETURN_NAMES = ("scratch_model",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/loaders"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "scratch_model": (folder_paths.get_filename_list("checkpoints"),),
            },
        }

    @staticmethod
    def load_model(model_path: str):
        model = ScratchDetector.load_model(
            device_ids=comfy.model_management.get_torch_device(),
            checkpoint_path=model_path,
        )
        return (model,)

    def run(self, scratch_model: str):
        model_path = folder_paths.get_full_path("checkpoints", scratch_model)
        if isinstance(model_path, tuple):
            model_path = model_path[0]
        return BOPBTL_LoadScratchMaskModel.load_model(model_path)


# ================================================================
# SCRATCH MASK GENERATOR
# ================================================================

class BOPBTL_ScratchMask:
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "bringing old photos back to life/image"

    INPUT_SIZE_METHODS = ["full_size", "resize_256", "scale_256"]

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "scratch_model": ("SCRATCH_MODEL",),
                "image": ("IMAGE",),
                "input_size": (self.INPUT_SIZE_METHODS, {"default": "full_size"}),
                "resize_method": (list(UPSCALE_METHODS.keys()), {"default": "bilinear"}),
            },
        }

    @staticmethod
    def detect_scratches(scratch_model, image, input_size, resize_method):
        input_dtype = image.dtype
        input_device = image.device
        image = image.permute(0, 3, 1, 2)

        masks = []
        for i in range(image.size()[0]):
            pil_image = torchvision.transforms.ToPILImage()(image[i])
            masks.append(ScratchDetector.detect_scratches(
                image=pil_image,
                model=scratch_model,
                device_ids=comfy.model_management.get_torch_device(),
                input_size=input_size,
                resize_method=UPSCALE_METHODS[resize_method],
            ))

        masks = torch.stack(masks)
        masks = masks.permute(1, 0, 2, 3)[0]
        masks = masks.to(input_device, dtype=input_dtype)
        return (masks,)

    def run(self, scratch_model, image, input_size, resize_method):
        return BOPBTL_ScratchMask.detect_scratches(scratch_model, image, input_size, resize_method)


# ================================================================
# RESTORATION NETWORK LOADER
# ================================================================

class BOPBTL_LoadRestoreOldPhotosModel:
    RETURN_TYPES = ("BOPBTL_MODELS",)
    RETURN_NAMES = ("bopbtl_models",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/loaders"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "device_ids": ("STRING", {"default": "0"}),
                "scratch_detection": (["True", "False"], {"default": "False"}),
                "mapping_patch_attention": (["True", "False"], {"default": "False"}),
                "mapping_net": (folder_paths.get_filename_list("checkpoints"),),
                "vae_b": (folder_paths.get_filename_list("vae"),),
                "vae_a": (folder_paths.get_filename_list("vae"),),
            },
        }

    @staticmethod
    def load_models(device_ids, scratch_detection, mapping_patch_attention,
                    mapping_net_path, vae_b_path, vae_a_path):

        opt = RestoreOptions()
        opt.initialize()
        opt = opt.parser.parse_args("")
        opt.isTrain = False
        opt.test_mode = "Full"

        opt.Quality_restore = not scratch_detection
        opt.Scratch_and_Quality_restore = scratch_detection

        opt.test_vae_a = vae_a_path
        opt.test_vae_b = vae_b_path
        opt.test_mapping_net = mapping_net_path
        opt.HR = mapping_patch_attention
        opt.gpu_ids = device_ids

        Restorer.parameter_set(opt)
        model = Restorer.load_model(opt)
        img_tf, mask_tf = Restorer.get_transforms()
        return ((opt, model, img_tf, mask_tf),)

    def run(self, device_ids, scratch_detection, mapping_patch_attention, mapping_net, vae_b, vae_a):
        return BOPBTL_LoadRestoreOldPhotosModel.load_models(
            [int(n) for n in device_ids.split(",")],
            scratch_detection == "True",
            mapping_patch_attention == "True",
            folder_paths.get_full_path("checkpoints", mapping_net),
            folder_paths.get_full_path("vae", vae_b),
            folder_paths.get_full_path("vae", vae_a),
        )


# ================================================================
# OLD PHOTO RESTORATION
# ================================================================

class BOPBTL_RestoreOldPhotos:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "bringing old photos back to life/image"

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "bopbtl_models": ("BOPBTL_MODELS",),
                "image": ("IMAGE",),
                "pad_mode": (["edge", "constant", "reflect", "symmetric", "none"], {"default": "edge"}),
                "pad_constant_value": ("INT", {"default": 0, "min": 0, "max": 255}),
                "pad_reflect_type": (["even", "odd"], {"default": "even"}),
            },
            "optional": {
                "scratch_mask": ("MASK",),
            },
        }

    @staticmethod
    def restore(image, bopbtl_models, pad_mode, pad_constant_value, pad_reflect_type, scratch_mask):
        opt, model, img_tf, mask_tf = bopbtl_models

        if pad_mode == "none":
            pad_mode = None

        input_dtype = image.dtype
        input_device = image.device

        image = image.permute(0, 3, 1, 2)
        restored = []

        for i in range(image.size(0)):
            pil_img = torchvision.transforms.ToPILImage()(image[i]).convert("RGB")

            if not opt.Scratch_and_Quality_restore:
                tf_img, tf_mask, _ = Restorer.transform_image(pil_img, img_tf, opt.test_mode)
            else:
                if scratch_mask is not None:
                    mask = torch.stack([scratch_mask[i]])
                else:
                    n, _, h, w = image.size()
                    mask = torch.zeros((n, h, w), dtype=image.dtype, device=image.device)

                pil_mask = torchvision.transforms.ToPILImage()(mask).convert("RGB")
                tf_img, tf_mask, _ = Restorer.transform_image_and_mask(
                    pil_img, img_tf, pil_mask, mask_tf,
                    opt.mask_dilation, pad_mode, pad_constant_value, pad_reflect_type
                )

            with torch.no_grad():
                device = opt.gpu_ids[0] if opt.gpu_ids[0] != -1 else "cpu"
                tf_img = tf_img.to(device)
                tf_mask = tf_mask.to(device)
                output = model.inference(tf_img, tf_mask)[0]
                output = (output + 1.0) / 2.0
                restored.append(output)

        restored = torch.stack(restored)
        restored = restored.permute(0, 2, 3, 1)
        return (restored.to(input_device, dtype=input_dtype),)

    def run(self, image, bopbtl_models, pad_mode, pad_constant_value, pad_reflect_type, scratch_mask=None):
        return BOPBTL_RestoreOldPhotos.restore(
            image, bopbtl_models, pad_mode, pad_constant_value, pad_reflect_type, scratch_mask
        )


# ================================================================
# INSIGHTFACE — FACE DETECTOR LOADER (NO DLIB)
# ================================================================

class BOPBTL_LoadFaceDetectorModel:
    RETURN_TYPES = ("FACE_DETECTOR",)
    RETURN_NAMES = ("face_detector",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/loaders"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @staticmethod
    def load_model():
        # InsightFace loads internally — just return placeholder
        return (None,)

    def run(self):
        return BOPBTL_LoadFaceDetectorModel.load_model()


# ================================================================
# FACE DETECTION USING INSIGHTFACE
# ================================================================

class BOPBTL_DetectFaces:
    RETURN_TYPES = ("FACE_COUNT", "IMAGE", "FACE_LANDMARKS")
    RETURN_NAMES = ("face_count", "cropped_faces", "face_landmarks")
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/image"

    class NoFacesDetected(Exception):
        pass

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "face_detector": ("FACE_DETECTOR",),
                "image": ("IMAGE",),
                "face_size": (["256", "512"], {"default": "512"}),
            },
        }

    @staticmethod
    def detect_faces(_, image, face_size, throw_error=False):
        face_size = int(face_size)

        input_dtype = image.dtype
        input_device = image.device
        faces = []
        face_counts = []
        landmarks_out = []

        image_bchw = image.permute(0, 3, 1, 2)

        for timg in image_bchw:
            np_img = np.array(torchvision.transforms.ToPILImage()(timg))
            lm_list = FaceDetector.get_face_landmarks(np_img)
            count = len(lm_list)
            face_counts.append(count)

            if count == 0:
                if throw_error:
                    raise BOPBTL_DetectFaces.NoFacesDetected("No faces detected")
                faces.append(timg.permute(1, 2, 0))
                continue

            aligned = FaceDetector.get_aligned_faces(lm_list, np_img, face_size)

            for af, lm in zip(aligned, lm_list):
                faces.append(torch.tensor(af, dtype=input_dtype, device=input_device))
                landmarks_out.append(lm)

        if len(faces) > 0:
            faces_t = torch.stack(faces)
        else:
            faces_t = image

        return ((face_counts, False), faces_t, landmarks_out)

    def run(self, face_detector, image, face_size):
        return BOPBTL_DetectFaces.detect_faces(face_detector, image, face_size)


# ================================================================
# FACE ENHANCEMENT
# (unchanged)
# ================================================================

class BOPBTL_LoadFaceEnhancerModel:
    RETURN_TYPES = ("FACE_ENHANCE_MODEL",)
    RETURN_NAMES = ("face_enhance_model",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/loaders"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "device_ids": ("STRING", {"default": "0"}),
                "face_enhance_model": (folder_paths.get_filename_list("checkpoints"),),
                "model_face_size": (["256", "512"], {"default": "512"}),
            },
        }

    @staticmethod
    def load_model(device_ids, face_enhance_model, model_face_size):
        load_size = int(model_face_size)

        from .Face_Enhancement.options.test_options import TestOptions as FE_Options
        from .Face_Enhancement import test_face as FE

        opt = FE_Options().parse(args="")
        opt.isTrain = False
        opt.gpu_ids = [int(n) for n in device_ids.split(",")]
        opt.label_nc = 18
        opt.no_instance = True
        opt.preprocess_model = "resize"
        opt.test_path_G = folder_paths.get_full_path("checkpoints", face_enhance_model)
        opt.no_parsing_map = True
        opt.load_size = load_size

        model = FE.load_model(opt)
        return ((model, load_size),)

    def run(self, device_ids, face_enhance_model, model_face_size):
        return BOPBTL_LoadFaceEnhancerModel.load_model(device_ids, face_enhance_model, model_face_size)


# ================================================================
# FACE ENHANCEMENT NODE (unchanged)
# ================================================================

class BOPBTL_EnhanceFaces:
    RETURN_TYPES = ("FACE_COUNT", "IMAGE")
    RETURN_NAMES = ("face_count", "enhanced_cropped_faces")
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/image"

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "face_enhance_model": ("FACE_ENHANCE_MODEL",),
                "face_count": ("FACE_COUNT",),
                "cropped_faces": ("IMAGE",),
            },
            "optional": {
                "face_parts": ("IMAGE,",),
            },
        }

    @staticmethod
    def enhance_faces(face_enhance_model, face_count, cropped_faces, face_parts=[]):
        face_counts, no_faces = face_count

        if no_faces:
            return (face_count, cropped_faces)

        model, load_size = face_enhance_model

        batch = 1 if load_size == 512 else 4
        input_dtype = cropped_faces.dtype
        input_device = cropped_faces.device

        cropped_faces = cropped_faces.permute(0, 3, 1, 2)
        pil_images = [torchvision.transforms.ToPILImage()(im) for im in cropped_faces]

        from .Face_Enhancement.data.face_dataset import FaceTensorDataset
        dataset = FaceTensorDataset()
        dataset.initialize("scale_width_and_crop", load_size, load_size, 1.0, False, True,
                           pil_images, face_parts)
        loader = DataLoader(dataset, batch_size=batch, shuffle=False)

        enhanced = []
        for b in loader:
            out = model(b, mode="inference")
            enhanced += out

        enhanced = torch.stack(enhanced).permute(0, 2, 3, 1)
        enhanced = (enhanced + 1) / 2
        return (face_count, enhanced.to(input_device, dtype=input_dtype))

    def run(self, face_enhance_model, face_count, cropped_faces, face_parts=[]):
        return BOPBTL_EnhanceFaces.enhance_faces(face_enhance_model, face_count, cropped_faces, face_parts)


# ================================================================
# FACE BLENDING (InsightFace warp-back)
# ================================================================

class BOPBTL_BlendFaces:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/image"

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "face_count": ("FACE_COUNT",),
                "enhanced_cropped_faces": ("IMAGE",),
                "face_landmarks": ("FACE_LANDMARKS",),
            },
        }

    @staticmethod
    def blend_faces(original_image, face_count, enhanced_cropped_faces, face_landmarks):
        fc, no_faces = face_count
        if no_faces:
            return (original_image,)

        input_dtype = original_image.dtype
        input_device = original_image.device

        np_image = tensor_images_to_numpy(original_image)
        np_enhanced = tensor_images_to_numpy(enhanced_cropped_faces)

        blended_np = FaceBlender.blend_faces(
            np_image, fc, np_enhanced, face_landmarks,
            enhanced_cropped_faces.shape[2]
        )

        blended_tensor = torch.stack([torch.tensor(img, dtype=input_dtype, device=input_device)
                                      for img in blended_np])
        return (blended_tensor,)

    def run(self, original_image, face_count, enhanced_cropped_faces, face_landmarks):
        return BOPBTL_BlendFaces.blend_faces(original_image, face_count, enhanced_cropped_faces, face_landmarks)


# ================================================================
# DETECT → ENHANCE → BLEND PIPELINE
# ================================================================

class BOPBTL_DetectEnhanceBlendFaces:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "bringing old photos back to life/image"

    @classmethod
    def INPUT_TYPES(self):
        return {
            "required": {
                "face_detector": ("FACE_DETECTOR",),
                "face_enhance_model": ("FACE_ENHANCE_MODEL",),
                "image": ("IMAGE",),
            },
        }

    @staticmethod
    def enhance_faces(face_detector, face_enhance_model, image):
        try:
            _, load_size = face_enhance_model
            fc, cropped, lm = BOPBTL_DetectFaces.detect_faces(
                face_detector, image, load_size, throw_error=True
            )
            _, enhanced = BOPBTL_EnhanceFaces.enhance_faces(
                face_enhance_model, fc, cropped
            )
            (blended,) = BOPBTL_BlendFaces.blend_faces(image, fc, enhanced, lm)
            return (blended,)
        except BOPBTL_DetectFaces.NoFacesDetected:
            print("[BOPBTL] No faces detected.")
            return (image,)

    def run(self, face_detector, face_enhance_model, image):
        return BOPBTL_DetectEnhanceBlendFaces.enhance_faces(
            face_detector, face_enhance_model, image
        )
