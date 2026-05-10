import os
import datetime
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy.ndimage import rotate, center_of_mass, label
from skimage import exposure, measure, morphology

# Disable MKL to avoid compatibility issues
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DISABLE_MKL'] = '1'

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Dropout, UpSampling2D, 
                                      concatenate, Activation, BatchNormalization, 
                                      Conv2DTranspose, Dense, Reshape, LayerNormalization,
                                      MultiHeadAttention, Add, GlobalAveragePooling2D, Layer)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger, Callback, ReduceLROnPlateau
import cv2
from tqdm import tqdm
import gc
import psutil
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter

print("=" * 80)
print("TransUNet Brain Tumor Segmentation System")
print("=" * 80)
print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {len(tf.config.list_physical_devices('GPU'))} GPU(s)")
if tf.config.list_physical_devices('GPU'):
    for gpu in tf.config.list_physical_devices('GPU'):
        print(f"  - {gpu}")
print("=" * 80)

# Configuration
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DATASET_DIR = os.environ.get('BRATS_DATA_DIR', r"D:\MRI\BraTS2020_TrainingData")
RESULTS_PATH = os.path.join(ROOT_DIR, "results")
SEGMENTED_IMAGES_PATH = os.path.join(RESULTS_PATH, "segmented_images", "transunet")
METRICS_PATH = os.path.join(RESULTS_PATH, "metrics")
TEST_METRICS_PATH = os.path.join(METRICS_PATH, "test")
TRAIN_METRICS_PATH = os.path.join(METRICS_PATH, "train")

os.makedirs(SEGMENTED_IMAGES_PATH, exist_ok=True)
os.makedirs(METRICS_PATH, exist_ok=True)
os.makedirs(TEST_METRICS_PATH, exist_ok=True)
os.makedirs(TRAIN_METRICS_PATH, exist_ok=True)

# TransUNet Configuration - Optimized for better performance
TRANSUNET_CONFIG = {
    'img_size': 240,
    'patch_size': 16,  # 240/16 = 15x15 patches
    'in_channels': 1,  # Changed from 2 to 1 for single modality
    'num_classes': 1,
    'embed_dim': 512,  # Reduced from 768 for faster training and less overfitting
    'num_heads': 8,    # Reduced from 12
    'num_layers': 6,   # Reduced from 12 - better for limited data
    'mlp_ratio': 4,
    'dropout_rate': 0.3,         # Increased from 0.1 to reduce overfitting
    'attn_dropout_rate': 0.3,    # Increased from 0.1 to reduce overfitting
}

# Training Configuration - Improved
MEMORY_CONFIG = {
    'max_patients': 369,      # Use all patients
    'train_patients': 369,    # Use all patients for training
    'batch_size': 2,
    'max_slices_per_patient': 10,  # Reduced back to 10 to avoid OOM
    'max_slices_evaluation': 10,   # Reduced back to 10 to avoid OOM
    'training_batch_size': 2,
    'prediction_batch_size': 2,
    'max_epochs': 100,        # Increased from 30 for better convergence
}

# Data Augmentation Configuration - Enhanced to reduce overfitting
AUGMENTATION_CONFIG = {
    'enabled': True,
    'rotation_range': 25,      # Increased from 15 to 25 degrees
    'flip_horizontal': True,
    'flip_vertical': True,
    'brightness_range': 0.3,   # Increased from 0.2 to 0.3 (±30%)
    'contrast_range': 0.3,     # Increased from 0.2 to 0.3 (±30%)
    'zoom_range': 0.15,        # Increased from 0.1 to 0.15 (±15%)
}

# Loss Function Configuration
LOSS_CONFIG = {
    'focal_loss_alpha': 0.25,
    'focal_loss_gamma': 2.0,
    'dice_weight': 1.0,
    'focal_weight': 1.0,
    'class_weight_tumor': 2.0,  # Weight tumor class higher
}

# Inference Configuration
INFERENCE_CONFIG = {
    'use_tta': True,           # Test-time augmentation for better predictions
    'tta_augmentations': 4,    # Number of augmentations (1=none, 2=h_flip, 3=+v_flip, 4=+both)
    'post_process': True,      # Apply morphological post-processing
    'min_tumor_size': 50,      # Minimum tumor size in pixels
}

# Training Optimization
TRAINING_OPTIMIZATION = {
    'mixed_precision': True,   # Use mixed precision for faster training (requires GPU)
    'xla_compilation': False,  # XLA compilation (may improve performance on some GPUs)
}

# Enable mixed precision training for faster training and lower memory usage
if TRAINING_OPTIMIZATION['mixed_precision']:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print("✓ Mixed precision training enabled (FP16)")
    except Exception as e:
        print(f"⚠ Could not enable mixed precision: {e}")

# ============================================================================
# Utility Functions
# ============================================================================

def get_memory_usage():
    """Get current memory usage in MB"""
    try:
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        return memory_mb
    except:
        return "Unknown"

def find_data_path():
    """Auto-detect BraTS data directory"""
    if USER_DATASET_DIR and os.path.isdir(USER_DATASET_DIR):
        # Check if BraTS patient folders exist directly in USER_DATASET_DIR
        try:
            contents = os.listdir(USER_DATASET_DIR)
            # If we find BraTS patient folders directly, use this path
            if any(d.startswith('BraTS') for d in contents):
                print(f"Using dataset path: {USER_DATASET_DIR}")
                return USER_DATASET_DIR
        except Exception:
            pass
        
        # Otherwise check for nested MICCAI_BraTS2020_TrainingData
        mic_dir = os.path.join(USER_DATASET_DIR, "MICCAI_BraTS2020_TrainingData")
        if os.path.isdir(mic_dir):
            print(f"Using dataset path: {mic_dir}")
            return mic_dir
        
        print(f"Using dataset path: {USER_DATASET_DIR}")
        return USER_DATASET_DIR
    
    candidates = [
        os.path.join(ROOT_DIR, "BraTS2020_TrainingData"),
        os.path.join(ROOT_DIR, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData"),
        os.path.join(ROOT_DIR, "archive", "BraTS2020_TrainingData"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            print(f"Using training data path: {path}")
            return path
    raise FileNotFoundError("Could not find BraTS training data directory")

DATA_PATH = find_data_path()

# ============================================================================
# TransUNet Architecture Components
# ============================================================================

class PatchEmbedding(Layer):
    """
    Split image into patches and embed them
    """
    def __init__(self, patch_size=16, embed_dim=768, **kwargs):
        super(PatchEmbedding, self).__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
    def build(self, input_shape):
        # CNN to extract patch embeddings
        self.projection = Conv2D(
            filters=self.embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding='valid',
            name='patch_projection'
        )
        super(PatchEmbedding, self).build(input_shape)
    
    def call(self, x):
        # x shape: (batch, height, width, channels)
        # Output: (batch, num_patches, embed_dim)
        x = self.projection(x)  # (batch, H/P, W/P, embed_dim)
        batch_size = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        x = tf.reshape(x, [batch_size, h * w, self.embed_dim])
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
        })
        return config


class PositionalEncoding(Layer):
    """
    Add positional encoding to patch embeddings
    """
    def __init__(self, num_patches, embed_dim, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        
    def build(self, input_shape):
        self.pos_embedding = self.add_weight(
            name='pos_embedding',
            shape=(1, self.num_patches, self.embed_dim),
            initializer='random_normal',
            trainable=True
        )
        super(PositionalEncoding, self).build(input_shape)
    
    def call(self, x):
        return x + self.pos_embedding
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'num_patches': self.num_patches,
            'embed_dim': self.embed_dim,
        })
        return config


class TransformerBlock(Layer):
    """
    Transformer encoder block with multi-head self-attention
    """
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, dropout_rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout_rate
        
    def build(self, input_shape):
        # Layer normalization
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        
        # Multi-head self-attention
        self.attn = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.embed_dim // self.num_heads,
            dropout=self.dropout_rate
        )
        
        # MLP
        mlp_hidden_dim = int(self.embed_dim * self.mlp_ratio)
        self.mlp = tf.keras.Sequential([
            Dense(mlp_hidden_dim, activation='gelu'),
            Dropout(self.dropout_rate),
            Dense(self.embed_dim),
            Dropout(self.dropout_rate)
        ])
        
        super(TransformerBlock, self).build(input_shape)
    
    def call(self, x, training=False):
        # Multi-head self-attention with residual connection
        attn_output = self.attn(
            self.norm1(x), self.norm1(x), 
            training=training
        )
        x = x + attn_output
        
        # MLP with residual connection
        mlp_output = self.mlp(self.norm2(x), training=training)
        x = x + mlp_output
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'mlp_ratio': self.mlp_ratio,
            'dropout_rate': self.dropout_rate,
        })
        return config


def create_cnn_encoder(inputs, base_filters=64):
    """
    CNN encoder to extract hierarchical features before transformer
    Returns skip connections for U-Net style decoder
    """
    # Encoder block 1
    conv1 = Conv2D(base_filters, 3, activation='relu', padding='same')(inputs)
    conv1 = Conv2D(base_filters, 3, activation='relu', padding='same')(conv1)
    conv1 = BatchNormalization()(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)  # 120x120
    
    # Encoder block 2
    conv2 = Conv2D(base_filters * 2, 3, activation='relu', padding='same')(pool1)
    conv2 = Conv2D(base_filters * 2, 3, activation='relu', padding='same')(conv2)
    conv2 = BatchNormalization()(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)  # 60x60
    
    # Encoder block 3
    conv3 = Conv2D(base_filters * 4, 3, activation='relu', padding='same')(pool2)
    conv3 = Conv2D(base_filters * 4, 3, activation='relu', padding='same')(conv3)
    conv3 = BatchNormalization()(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)  # 30x30
    
    return pool3, [conv1, conv2, conv3]


def create_cnn_decoder(encoded, skip_connections, num_classes=1):
    """
    CNN decoder with skip connections from encoder
    TransUNet decoder needs to upsample from transformer output (15x15) 
    back to original image size (240x240)
    """
    conv1, conv2, conv3 = skip_connections
    # conv1: 240x240x64, conv2: 120x120x128, conv3: 60x60x256
    # encoded: 15x15x768
    
    # First upsample to match conv3 size (60x60)
    # We need to go from 15x15 to 30x30 to 60x60
    up0 = Conv2DTranspose(512, 2, strides=(2, 2), padding='same')(encoded)  # 30x30x512
    up0 = BatchNormalization()(up0)
    up0 = Activation('relu')(up0)
    
    # Decoder block 1: 30x30 -> 60x60 to match conv3
    up1 = Conv2DTranspose(256, 2, strides=(2, 2), padding='same')(up0)  # 60x60x256
    up1 = BatchNormalization()(up1)
    up1 = Activation('relu')(up1)
    merge1 = concatenate([conv3, up1], axis=3)
    dec1 = Conv2D(256, 3, activation='relu', padding='same')(merge1)
    dec1 = Conv2D(256, 3, activation='relu', padding='same')(dec1)
    dec1 = BatchNormalization()(dec1)
    dec1 = Dropout(0.2)(dec1)
    
    # Decoder block 2: 60x60 -> 120x120 to match conv2
    up2 = Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(dec1)  # 120x120x128
    up2 = BatchNormalization()(up2)
    up2 = Activation('relu')(up2)
    merge2 = concatenate([conv2, up2], axis=3)
    dec2 = Conv2D(128, 3, activation='relu', padding='same')(merge2)
    dec2 = Conv2D(128, 3, activation='relu', padding='same')(dec2)
    dec2 = BatchNormalization()(dec2)
    dec2 = Dropout(0.2)(dec2)
    
    # Decoder block 3: 120x120 -> 240x240 to match conv1
    up3 = Conv2DTranspose(64, 2, strides=(2, 2), padding='same')(dec2)  # 240x240x64
    up3 = BatchNormalization()(up3)
    up3 = Activation('relu')(up3)
    merge3 = concatenate([conv1, up3], axis=3)
    dec3 = Conv2D(64, 3, activation='relu', padding='same')(merge3)
    dec3 = Conv2D(64, 3, activation='relu', padding='same')(dec3)
    dec3 = BatchNormalization()(dec3)
    dec3 = Dropout(0.2)(dec3)
    
    # Output layer
    outputs = Conv2D(num_classes, 1, activation='sigmoid')(dec3)
    
    return outputs


def create_transunet(config=TRANSUNET_CONFIG, modality='t1ce'):
    """
    Create TransUNet model combining CNN and Transformer
    """
    img_size = config['img_size']
    patch_size = config['patch_size']
    in_channels = 2 if modality.lower() == 'combined' else 1

    num_classes = config['num_classes']
    embed_dim = config['embed_dim']
    num_heads = config['num_heads']
    num_layers = config['num_layers']
    mlp_ratio = config['mlp_ratio']
    dropout_rate = config['dropout_rate']
    
    num_patches = (img_size // patch_size) ** 2
    
    # Input
    inputs = Input(shape=(img_size, img_size, in_channels))
    
    # CNN Encoder - extract hierarchical features
    print("Building CNN Encoder...")
    cnn_output, skip_connections = create_cnn_encoder(inputs, base_filters=64)
    
    # Patch Embedding - convert CNN features to patches
    print("Building Patch Embedding...")
    patch_embed = PatchEmbedding(patch_size=2, embed_dim=embed_dim)(cnn_output)
    
    # Positional Encoding
    print("Building Positional Encoding...")
    # After 3 pooling layers (240->120->60->30) and patch_size=2, we have (30/2)^2 = 225 patches
    actual_patches = ((img_size // 8) // 2) ** 2  # 225 patches
    pos_embed = PositionalEncoding(actual_patches, embed_dim)(patch_embed)
    
    # Transformer Encoder
    print(f"Building Transformer with {num_layers} layers...")
    x = pos_embed
    for i in range(num_layers):
        x = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout_rate=dropout_rate,
            name=f'transformer_block_{i}'
        )(x)
    
    # Reshape transformer output back to spatial dimensions
    print("Reshaping Transformer output...")
    def dynamic_reshape(tensor):
        shape = tf.shape(tensor)
        batch_size = shape[0]
        num_patches = shape[1]
        dim = shape[2]
        spatial_dim = tf.cast(tf.math.sqrt(tf.cast(num_patches, tf.float32)), tf.int32)
        return tf.reshape(tensor, [batch_size, spatial_dim, spatial_dim, dim])
    
    from tensorflow.keras.layers import Lambda
    x = Lambda(dynamic_reshape)(x)
    
    # CNN Decoder with skip connections
    print("Building CNN Decoder...")
    outputs = create_cnn_decoder(x, skip_connections, num_classes=num_classes)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='TransUNet')
    
    print("TransUNet Model Created Successfully!")
    return model


# ============================================================================
# Loss Functions and Metrics
# ============================================================================

def dice_coefficient(y_true, y_pred, smooth=1.0):
    """Dice coefficient for evaluation"""
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)  # Use consistent 0.5 threshold
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred, smooth=1e-6):
    """Dice loss for training with smoothing to handle empty masks"""
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    union = tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f)
    
    # Add smoothing to prevent division by zero and instability with empty masks
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    """
    Focal Loss to handle class imbalance
    Focuses on hard examples and reduces loss for well-classified examples
    """
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    
    # Calculate focal loss for positive class (tumor)
    cross_entropy = -y_true * tf.math.log(y_pred)
    weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
    focal = weight * cross_entropy
    
    # Calculate focal loss for negative class (background)
    bce_background = -(1 - alpha) * (1 - y_true) * tf.math.log(1 - y_pred) * tf.pow(y_pred, gamma)
    
    return tf.reduce_mean(focal + bce_background)


def tversky_loss(y_true, y_pred, alpha=0.8, beta=0.2, smooth=1.0):  # Increased alpha from 0.7 to 0.8, reduced beta from 0.3 to 0.2
    """
    Tversky loss - emphasizes false negatives (missed tumors)
    alpha: weight for false negatives (increased to reduce missed tumors)
    beta: weight for false positives
    """
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    
    true_pos = tf.reduce_sum(y_true_f * y_pred_f)
    false_neg = tf.reduce_sum(y_true_f * (1 - y_pred_f))
    false_pos = tf.reduce_sum((1 - y_true_f) * y_pred_f)
    
    tversky_index = (true_pos + smooth) / (true_pos + alpha * false_neg + beta * false_pos + smooth)
    return 1 - tversky_index


def combined_loss_improved(y_true, y_pred):
    """
    Improved combined loss with adaptive weighting for small/no tumor cases
    Combines Dice + BCE with stability for empty masks
    """
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = 1e-6
    
    # Dice loss with smoothing
    dice = dice_loss(y_true, y_pred, smooth=smooth)
    
    # Binary cross-entropy (more stable for empty masks)
    bce = tf.keras.backend.mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    
    # Calculate tumor volume to detect small/no tumor cases
    tumor_present = tf.keras.backend.sum(y_true)
    
    # Adaptive weighting: reduce weight for very small or no tumor cases
    # If tumor_present < 100 pixels, reduce weight to 0.3, otherwise 1.0
    # Cast weight to match dice dtype for mixed precision compatibility
    weight = tf.where(tumor_present > 100.0, 1.0, 0.3)
    weight = tf.cast(weight, dtype=dice.dtype)
    
    # Combine with adaptive weighting - cast constants to match dtype
    combined = tf.cast(0.5, dtype=dice.dtype) * dice + tf.cast(0.5, dtype=bce.dtype) * bce
    return weight * combined


def combined_loss(y_true, y_pred):
    """Enhanced combined loss: Binary crossentropy + Dice loss with smoothing"""
    # Cast to float32 for mixed precision compatibility
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = 1e-6
    bce = tf.keras.backend.mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    dice = dice_loss(y_true, y_pred, smooth=smooth)
    # Cast constants to match tensor dtype for mixed precision compatibility
    return tf.cast(0.5, dtype=bce.dtype) * bce + tf.cast(0.5, dtype=dice.dtype) * dice


def iou_metric(y_true, y_pred):
    """Intersection over Union (IoU) metric - ensures values between 0 and 1"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)  # Consistent threshold of 0.5
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    iou = (intersection + 1e-7) / (union + 1e-7)
    # Clip to ensure value is between 0 and 1
    return tf.clip_by_value(iou, 0.0, 1.0)


def post_process_prediction(prediction, min_tumor_size=20, apply_morphology=True, threshold=0.35):
    """
    Post-process prediction with morphological operations and connected component analysis.
    Removes small false positives while preserving irregular/satellite tumor regions.
    
    Key design decisions:
    - MORPH_OPEN with 3x3 only when total area is large enough (avoids erasing small components)
    - MORPH_CLOSE with a 2x2 kernel only (3x3 merges satellite lesions into one blob)
    - Keep all components >= min_tumor_size (preserve multi-focal tumors)
    """
    prediction_binary = (prediction > threshold).astype(np.uint8)
    
    if apply_morphology and np.sum(prediction_binary) > 0:
        total_predicted = np.sum(prediction_binary)
        
        # Only apply opening when area is large enough; 3x3 opening erases ~9px components
        if total_predicted >= 100:
            kernel_open = np.ones((3, 3), np.uint8)
            prediction_binary = cv2.morphologyEx(prediction_binary, cv2.MORPH_OPEN, kernel_open)
        
        # Use 2x2 kernel for closing: fills tiny holes within each component
        # but does NOT bridge gaps between satellite lesions (unlike 3x3)
        kernel_close = np.ones((2, 2), np.uint8)
        prediction_binary = cv2.morphologyEx(prediction_binary, cv2.MORPH_CLOSE, kernel_close)
    
    # Remove small connected components (keeps multi-focal/satellite regions >= min_tumor_size)
    if np.sum(prediction_binary) > 0:
        labeled_mask, num_features = label(prediction_binary)
        
        if num_features > 0:
            component_sizes = np.bincount(labeled_mask.flat)[1:]  # Exclude background
            
            # Keep ALL components at or above min_tumor_size threshold
            valid_components = [
                i for i, size in enumerate(component_sizes, 1)
                if size >= min_tumor_size
            ]
            
            if len(valid_components) > 0:
                prediction_binary = np.isin(labeled_mask, valid_components).astype(np.uint8)
            else:
                prediction_binary = np.zeros_like(prediction_binary)
    
    return prediction_binary.astype(np.float32)


def calculate_conditional_metrics(y_true, y_pred, y_pred_binary):
    """
    Calculate metrics conditionally based on tumor presence
    Better handles cases with no tumor in ground truth
    All metrics are guaranteed to be between 0 and 1
    """
    # Ensure numpy arrays
    if hasattr(y_true, 'numpy'):
        y_true = y_true.numpy()
    if hasattr(y_pred, 'numpy'):
        y_pred = y_pred.numpy()
    if hasattr(y_pred_binary, 'numpy'):
        y_pred_binary = y_pred_binary.numpy()
    
    tumor_pixels_gt = np.sum(y_true)
    tumor_pixels_pred = np.sum(y_pred_binary)
    
    # Calculate metrics
    if tumor_pixels_gt > 0:
        # Standard metrics when tumor is present
        # Dice coefficient
        dice_result = dice_coefficient(y_true, y_pred)
        if hasattr(dice_result, 'numpy'):
            dice = float(dice_result.numpy())
        else:
            dice = float(dice_result)
        dice = np.clip(dice, 0.0, 1.0)
        
        # IoU - calculate directly with numpy for accuracy
        y_true_flat = y_true.flatten()
        y_pred_binary_flat = y_pred_binary.flatten()
        intersection = np.sum(y_true_flat * y_pred_binary_flat)
        union = np.sum(y_true_flat) + np.sum(y_pred_binary_flat) - intersection
        if union > 0:
            iou = intersection / union
        else:
            iou = 0.0
        iou = np.clip(iou, 0.0, 1.0)
        
        # F1 Score - calculate properly
        tp = np.sum(y_true_flat * y_pred_binary_flat)
        fp = np.sum((1 - y_true_flat) * y_pred_binary_flat)
        fn = np.sum(y_true_flat * (1 - y_pred_binary_flat))
        
        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0
        
        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        f1 = np.clip(f1, 0.0, 1.0)
    else:
        # No tumor in ground truth - use specificity-based metrics
        if tumor_pixels_pred == 0:
            # Correctly predicted no tumor
            dice = 1.0
            iou = 1.0
            f1 = 1.0
        else:
            # False positive - predicted tumor where there is none
            dice = 0.0
            iou = 0.0
            f1 = 0.0
    
    return float(dice), float(iou), float(f1)


# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

def augment_slice(image, mask):
    """
    Apply random data augmentation to image and mask
    Helps improve model generalization and reduce overfitting
    """
    if not AUGMENTATION_CONFIG['enabled']:
        return image, mask
    
    # Random rotation (±15 degrees)
    if np.random.random() > 0.5:
        angle = np.random.uniform(-AUGMENTATION_CONFIG['rotation_range'], 
                                  AUGMENTATION_CONFIG['rotation_range'])
        image = rotate(image, angle, axes=(0, 1), reshape=False, order=1)
        mask = rotate(mask, angle, axes=(0, 1), reshape=False, order=0)
    
    # Random horizontal flip
    if AUGMENTATION_CONFIG['flip_horizontal'] and np.random.random() > 0.5:
        image = np.flip(image, axis=1).copy()
        mask = np.flip(mask, axis=1).copy()
    
    # Random vertical flip
    if AUGMENTATION_CONFIG['flip_vertical'] and np.random.random() > 0.5:
        image = np.flip(image, axis=0).copy()
        mask = np.flip(mask, axis=0).copy()
    
    # Random brightness adjustment
    if np.random.random() > 0.5:
        brightness_factor = 1 + np.random.uniform(-AUGMENTATION_CONFIG['brightness_range'], 
                                                   AUGMENTATION_CONFIG['brightness_range'])
        image = np.clip(image * brightness_factor, 0, 1)
    
    # Random contrast adjustment
    if np.random.random() > 0.5:
        contrast_factor = 1 + np.random.uniform(-AUGMENTATION_CONFIG['contrast_range'], 
                                                AUGMENTATION_CONFIG['contrast_range'])
        mean = np.mean(image, axis=(0, 1), keepdims=True)
        image = np.clip((image - mean) * contrast_factor + mean, 0, 1)
    
    return image, mask


def load_nifti_file(filepath):
    """Load NIfTI file and return numpy array"""
    try:
        img = nib.load(filepath)
        data = img.get_fdata()
        return data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def normalize_volume(volume):
    """Normalize volume to 0-1 range"""
    if np.max(volume) > 0:
        return (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    return volume


def extract_slices(patient_path, max_slices=5, modality='t1ce'):
    """
    Extract slices from a patient's MRI scans

    Args:
        patient_path: Path to patient directory
        max_slices: Maximum number of slices to extract
        modality: Which modality to use ('t1ce' or 'flair')
    """
    try:
        # Load modalities - try both .nii and .nii.gz extensions
        patient_name = os.path.basename(patient_path)
        
        # Try .nii first, then .nii.gz
        for ext in [".nii", ".nii.gz"]:
            t1ce_path = os.path.join(patient_path, patient_name + "_t1ce" + ext)
            flair_path = os.path.join(patient_path, patient_name + "_flair" + ext)
            seg_path = os.path.join(patient_path, patient_name + "_seg" + ext)
            
            if all(os.path.exists(p) for p in [t1ce_path, flair_path, seg_path]):
                break
        else:
            # Files not found with either extension
            return None, None
        
        t1ce = load_nifti_file(t1ce_path)
        flair = load_nifti_file(flair_path)
        seg = load_nifti_file(seg_path)
        
        if t1ce is None or flair is None or seg is None:
            return None, None
        
        # Normalize
        t1ce = normalize_volume(t1ce)
        flair = normalize_volume(flair)

        # We don't select a single volume yet if modality is combined
        if modality.lower() not in ['t1ce', 'flair', 'combined']:
            raise ValueError(f"Unknown modality: {modality}. Use 't1ce', 'flair', or 'combined'")
        
        # Find slices with tumor (categorize by tumor size)
        tumor_slices = []
        large_tumor_slices = []  # Slices with substantial tumor
        
        for i in range(seg.shape[2]):
            tumor_pixels = np.sum(seg[:, :, i])
            if tumor_pixels > 100:  # Has significant tumor
                tumor_slices.append(i)
                if tumor_pixels > 500:  # Substantial tumor
                    large_tumor_slices.append(i)
        
        if len(tumor_slices) == 0:
            return None, None
        
        # Class balancing: prioritize slices with more tumor (70/30 split)
        # This helps the model learn tumor features better
        if len(large_tumor_slices) >= max_slices * 0.7:
            # Sample 70% from large tumor slices, 30% from all tumor slices
            n_large = int(max_slices * 0.7)
            n_regular = max_slices - n_large
            
            large_indices = np.linspace(0, len(large_tumor_slices) - 1, n_large, dtype=int)
            regular_indices = np.linspace(0, len(tumor_slices) - 1, n_regular, dtype=int)
            
            selected_slices = [large_tumor_slices[i] for i in large_indices]
            selected_slices += [tumor_slices[i] for i in regular_indices]
            selected_slices = list(set(selected_slices))[:max_slices]  # Remove duplicates
        else:
            # Not enough large tumor slices, use regular sampling
            selected_indices = np.linspace(0, len(tumor_slices) - 1, min(max_slices, len(tumor_slices)), dtype=int)
            selected_slices = [tumor_slices[i] for i in selected_indices]
        
        images = []
        masks = []
        for slice_idx in selected_slices:
            t1ce_slice = cv2.resize(t1ce[:, :, slice_idx], (240, 240))
            flair_slice = cv2.resize(flair[:, :, slice_idx], (240, 240))
            
            if modality.lower() == 't1ce':
                img_slice = np.expand_dims(t1ce_slice, axis=-1)
            elif modality.lower() == 'flair':
                img_slice = np.expand_dims(flair_slice, axis=-1)
            else:
                # Combined modality
                img_slice = np.stack([t1ce_slice, flair_slice], axis=-1)
            
            # Binary mask (any tumor class)
            mask_slice = cv2.resize(seg[:, :, slice_idx], (240, 240), interpolation=cv2.INTER_NEAREST)
            mask_slice = (mask_slice > 0).astype(np.float32)
            
            # Apply data augmentation
            img_slice, mask_slice = augment_slice(img_slice, mask_slice)
            
            images.append(img_slice.astype(np.float32))
            masks.append(mask_slice.astype(np.float32))
        
        return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)
    
    except Exception as e:
        print(f"Error processing patient {patient_path}: {e}")
        return None, None


def load_dataset(data_path, max_patients=300, max_slices_per_patient=5, modality='t1ce'):
    """
    Load BraTS dataset. Returns per-patient lists to allow patient-level splitting.

    Args:
        data_path: Path to the dataset directory
        max_patients: Maximum number of patients to load
        max_slices_per_patient: Maximum slices per patient
        modality: Which modality to use ('t1ce' or 'flair')
    """
    print(f"\nLoading dataset from: {data_path}")
    print(f"Modality: {modality.upper()}")
    print(f"Max patients: {max_patients}, Max slices per patient: {max_slices_per_patient}")

    patient_dirs = sorted([d for d in os.listdir(data_path)
                   if os.path.isdir(os.path.join(data_path, d)) and d.startswith('BraTS')])

    patient_dirs = patient_dirs[:max_patients]
    print(f"Found {len(patient_dirs)} patient directories")

    all_images = []
    all_masks = []
    patient_names = []  # Track patient names

    for patient_dir in tqdm(patient_dirs, desc="Loading patients"):
        patient_path = os.path.join(data_path, patient_dir)
        images, masks = extract_slices(patient_path, max_slices=max_slices_per_patient, modality=modality)

        if images is not None and masks is not None:
            all_images.append(images)
            all_masks.append(masks)
            patient_names.append(patient_dir)  # Store patient name

    if len(all_images) == 0:
        raise ValueError("No valid patient data loaded!")

    print(f"Loaded slices from {len(all_images)} patients")
    print(f"Memory usage: {get_memory_usage():.2f} MB")

    # Return per-patient lists so the caller can split on patients
    return all_images, all_masks, patient_names  # Now returns patient names too


# ============================================================================
# Training
# ============================================================================

class ExcelMetricsLogger(Callback):
    """Save training and validation metrics to both Excel and CSV after each epoch"""
    def __init__(self, filepath, model_name):
        super().__init__()
        self.filepath = filepath
        self.model_name = model_name
        self.metrics_data = []
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        print(f"\n{self.model_name} - Epoch {epoch + 1} Metrics:")
        
        # Collect all metrics for this epoch
        epoch_data = {'Epoch': epoch + 1}
        
        # Add all available metrics from logs
        for key, value in logs.items():
            epoch_data[key] = value
            print(f"  {key}: {value:.6f}")
        
        self.metrics_data.append(epoch_data)
        
        # Save to both CSV and Excel
        self.save_to_csv()
        self.save_to_excel()
    
    def save_to_csv(self):
        """Save metrics to CSV file"""
        try:
            df = pd.DataFrame(self.metrics_data)
            csv_path = self.filepath.replace('.xlsx', '.csv')
            df.to_csv(csv_path, index=False)
            print(f"  ✓ Saved CSV metrics to: {csv_path}")
        except Exception as e:
            print(f"  ✗ Error saving CSV: {e}")
    
    def save_to_excel(self):
        """Save metrics to Excel file with formatting"""
        try:
            df = pd.DataFrame(self.metrics_data)
            
            # Create Excel workbook
            wb = Workbook()
            ws = wb.active
            ws.title = f"{self.model_name}_Metrics"
            
            # Add title row
            title_row = 1
            max_col_letter = get_column_letter(len(df.columns))
            ws.merge_cells(f'A{title_row}:{max_col_letter}{title_row}')
            title_cell = ws[f'A{title_row}']
            title_cell.value = f"{self.model_name} - Training & Validation Metrics"
            title_cell.font = Font(size=14, bold=True, color="FFFFFF")
            title_cell.alignment = Alignment(horizontal='center', vertical='center')
            title_cell.fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
            
            # Add headers
            header_row = 2
            for col_idx, header in enumerate(df.columns, 1):
                cell = ws.cell(row=header_row, column=col_idx)
                cell.value = header.replace('_', ' ').title()
                cell.font = Font(bold=True, size=11)
                cell.fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
                cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Add data rows
            for row_idx, (_, row_data) in enumerate(df.iterrows(), 3):
                for col_idx, value in enumerate(row_data, 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    if isinstance(value, (int, np.integer)):
                        cell.value = int(value)
                    elif isinstance(value, (float, np.floating)):
                        cell.value = float(value)
                        cell.number_format = '0.000000'
                    else:
                        cell.value = value
                    cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Auto-adjust column widths
            for col_idx, column in enumerate(df.columns, 1):
                column_letter = get_column_letter(col_idx)
                max_length = len(str(column))
                for row_idx in range(len(df)):
                    try:
                        cell_value = str(df.iloc[row_idx, col_idx - 1])
                        if len(cell_value) > max_length:
                            max_length = len(cell_value)
                    except:
                        pass
                adjusted_width = min(max_length + 3, 25)
                ws.column_dimensions[column_letter].width = adjusted_width
            
            # Save workbook
            wb.save(self.filepath)
            print(f"  ✓ Saved Excel metrics to: {self.filepath}")
            
        except Exception as e:
            print(f"  ✗ Error saving Excel: {e}")
            import traceback
            traceback.print_exc()

class PerEpochDataSaver(Callback):
    """
    Custom callback to save per-epoch train and test dataset predictions and metrics
    Saves both predictions (as numpy arrays) and detailed metrics (as CSV)
    """
    
    def __init__(self, train_data, val_data, model_name, results_path, 
                 save_predictions=True, save_metrics=True, max_samples=100):
        """
        Initialize PerEpochDataSaver callback
        
        Args:
            train_data: Training data generator or (X_train, y_train) tuple
            val_data: Validation data generator or (X_val, y_val) tuple
            model_name: Name of the model for file naming
            results_path: Base path to save results
            save_predictions: Whether to save prediction arrays (can be large)
            save_metrics: Whether to save detailed metrics CSV
            max_samples: Maximum number of samples to save predictions for (to limit file size)
        """
        super().__init__()
        self.train_data = train_data
        self.val_data = val_data
        self.model_name = model_name
        self.results_path = results_path
        self.save_predictions = save_predictions
        self.save_metrics = save_metrics
        self.max_samples = max_samples
        
        # Create directories for epoch-wise data
        self.epoch_data_path = os.path.join(METRICS_PATH, 'epoch_data')
        
        os.makedirs(self.epoch_data_path, exist_ok=True)
        
        # Initialize metrics storage
        self.all_metrics = []
        
        print(f"✅ PerEpochDataSaver initialized for {model_name}")
        print(f"   Epoch data path: {self.epoch_data_path}")
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch"""
        logs = logs or {}
        epoch_num = epoch + 1
        
        print(f"\n{'='*60}")
        print(f"Saving per-epoch data for {self.model_name} - Epoch {epoch_num}")
        print(f"{'='*60}")
        
        try:
            # Prepare epoch metrics dictionary
            epoch_metrics = {
                'epoch': epoch_num,
                'model': self.model_name,
            }
            
            # Add training and validation metrics from logs
            for key, value in logs.items():
                epoch_metrics[key] = float(value) if value is not None else None
            
            # Evaluate on training data samples
            print(f"📊 Evaluating on training data...")
            train_metrics, train_predictions = self._evaluate_on_data(
                self.train_data, 
                prefix='train',
                epoch_num=epoch_num
            )
            epoch_metrics.update(train_metrics)
            
            # Evaluate on validation data samples
            print(f"📊 Evaluating on validation data...")
            val_metrics, val_predictions = self._evaluate_on_data(
                self.val_data,
                prefix='val',
                epoch_num=epoch_num
            )
            epoch_metrics.update(val_metrics)
            
            # Save predictions if enabled
            if self.save_predictions:
                self._save_predictions(epoch_num, train_predictions, val_predictions)
            
            # Add to metrics history
            self.all_metrics.append(epoch_metrics)
            
            # Save metrics to CSV
            if self.save_metrics:
                self._save_metrics_csv()
            
            print(f"✅ Epoch {epoch_num} data saved successfully!")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"⚠️ Error saving epoch {epoch_num} data: {e}")
            import traceback
            traceback.print_exc()
    
    def _evaluate_on_data(self, data, prefix='train', epoch_num=1):
        """
        Evaluate model on given data and compute detailed metrics
        
        Args:
            data: Data generator or (X, y) tuple
            prefix: 'train' or 'val' for metric naming
            epoch_num: Current epoch number
            
        Returns:
            metrics: Dictionary of computed metrics
            predictions: Dictionary with inputs, targets, and predictions
        """
        metrics = {}
        predictions = {'inputs': [], 'targets': [], 'predictions': []}
        
        try:
            # Extract samples from data
            if isinstance(data, tuple):
                # Data is (X, y) tuple
                X, y = data
                if len(X) > self.max_samples:
                    indices = np.random.choice(len(X), self.max_samples, replace=False)
                    X_sample = X[indices]
                    y_sample = y[indices]
                else:
                    X_sample = X
                    y_sample = y
            else:
                # Data is a generator
                X_sample, y_sample = self._sample_from_generator(data, self.max_samples)
            
            # Make predictions
            y_pred = self.model.predict(X_sample, verbose=0, batch_size=2)
            
            # Store predictions
            predictions['inputs'] = X_sample[:10]  # Save only first 10 for memory
            predictions['targets'] = y_sample[:10]
            predictions['predictions'] = y_pred[:10]
            
            # Compute metrics with consistent 0.5 threshold
            y_pred_binary = (y_pred > 0.5).astype(np.float32)
            y_true_flat = y_sample.squeeze(-1).flatten()  # Squeeze channel dim before flattening
            y_pred_flat = y_pred_binary.squeeze(-1).flatten()
            
            # Accuracy
            accuracy = np.mean(y_true_flat == y_pred_flat)
            metrics[f'{prefix}_accuracy_computed'] = float(accuracy)
            
            # True Positives, False Positives, False Negatives, True Negatives
            tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
            fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
            fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
            tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
            
            # Dice Coefficient
            intersection = np.sum(y_true_flat * y_pred_flat)
            dice = (2.0 * intersection) / (np.sum(y_true_flat) + np.sum(y_pred_flat) + 1e-7)
            metrics[f'{prefix}_dice'] = float(dice)
            
            # IoU (Intersection over Union)
            union = np.sum(y_true_flat) + np.sum(y_pred_flat) - intersection
            iou = intersection / (union + 1e-7)
            metrics[f'{prefix}_iou'] = float(iou)
            
            # Specificity
            specificity = tn / (tn + fp + 1e-7)
            metrics[f'{prefix}_specificity'] = float(specificity)
            
            print(f"   {prefix.upper()} - Accuracy: {accuracy:.4f}, Dice: {dice:.4f}, IoU: {iou:.4f}")
            
        except Exception as e:
            print(f"   ⚠️ Error evaluating {prefix} data: {e}")
            import traceback
            traceback.print_exc()
        
        return metrics, predictions
    
    def _sample_from_generator(self, generator, max_samples):
        """Sample a limited number of batches from a generator"""
        X_samples = []
        y_samples = []
        total_samples = 0
        
        for batch_X, batch_y in generator:
            X_samples.append(batch_X)
            y_samples.append(batch_y)
            total_samples += len(batch_X)
            
            if total_samples >= max_samples:
                break
        
        if len(X_samples) == 0:
            return np.array([]), np.array([])
        
        X = np.concatenate(X_samples, axis=0)[:max_samples]
        y = np.concatenate(y_samples, axis=0)[:max_samples]
        
        return X, y
    
    def _save_predictions(self, epoch_num, train_preds, val_preds):
        """Save prediction arrays to disk (Disabled per user request to save space)"""
        pass

    
    def _save_metrics_csv(self):
        """Save all metrics to CSV file"""
        try:
            csv_file = os.path.join(self.epoch_data_path, f'{self.model_name}_per_epoch_metrics.csv')
            df = pd.DataFrame(self.all_metrics)
            df.to_csv(csv_file, index=False)
            print(f"   📊 Metrics CSV updated: {csv_file}")
            
        except Exception as e:
            print(f"   ⚠️ Error saving metrics CSV: {e}")


def train_transunet(modality='t1ce'):
    """
    Train TransUNet model

    Args:
        modality: Which modality to use ('t1ce' or 'flair')
    """
    print("\n" + "=" * 80)
    print(f"TRAINING TRANSUNET MODEL - {modality.upper()}")
    print("=" * 80)

    # Load data
    print("\nStep 1: Loading dataset...")
    patient_images, patient_masks, _ = load_dataset(  # Ignore patient_names for training
        DATA_PATH,
        max_patients=MEMORY_CONFIG['train_patients'],
        max_slices_per_patient=MEMORY_CONFIG['max_slices_per_patient'],
        modality=modality
    )
    
    # Split data — patient-level split to avoid data leakage
    print("\nStep 2: Splitting dataset (patient-level)...")
    n_patients = len(patient_images)
    indices = np.arange(n_patients)
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
    
    X_train = np.concatenate([patient_images[i] for i in train_idx], axis=0)
    y_train = np.concatenate([patient_masks[i] for i in train_idx], axis=0)
    X_val   = np.concatenate([patient_images[i] for i in val_idx],   axis=0)
    y_val   = np.concatenate([patient_masks[i] for i in val_idx],     axis=0)
    
    # Free memory
    del patient_images
    del patient_masks
    gc.collect()
    
    y_train = np.expand_dims(y_train, axis=-1)
    y_val   = np.expand_dims(y_val,   axis=-1)
    
    print(f"Training set: {X_train.shape[0]} slices from {len(train_idx)} patients")
    print(f"Validation set: {X_val.shape[0]} slices from {len(val_idx)} patients")
    
    # Create model
    print("\nStep 3: Creating TransUNet model...")
    model = create_transunet(TRANSUNET_CONFIG, modality=modality)
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Compile model
    print("\nStep 4: Compiling model...")
    print("Using improved loss function: Focal + Dice + Tversky")
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=combined_loss_improved,  # Use improved loss function
        metrics=[
            dice_coefficient,
            iou_metric,
            'accuracy',
            tf.keras.metrics.Precision(thresholds=0.5, name='precision'),
            tf.keras.metrics.Recall(thresholds=0.5, name='recall'),
        ]
    )
    
    # Callbacks
    model_weights_path = os.path.join(RESULTS_PATH, f"transunet_best_{modality}.weights.h5")
    
    callbacks = [
        ModelCheckpoint(
            model_weights_path, 
            save_best_only=True, 
            monitor='val_dice_coefficient', 
            mode='max', 
            verbose=1,
            save_weights_only=True  # Save only weights to avoid HDF5 model structure issues
        ),
        EarlyStopping(patience=10, restore_best_weights=True, monitor='val_dice_coefficient', mode='max', verbose=1),  # Reduced from 15 to 10
        ReduceLROnPlateau(monitor='val_dice_coefficient', factor=0.5, patience=5, min_lr=1e-7, mode='max', verbose=1),  # Reduced from 7 to 5
        ExcelMetricsLogger(os.path.join(TRAIN_METRICS_PATH, f"transunet_train_{modality}.xlsx"), f"TransUNet_Train_{modality.upper()}"),
        PerEpochDataSaver(
            train_data=(X_train, y_train),
            val_data=(X_val, y_val),
            model_name=f'transunet_{modality}',
            results_path=RESULTS_PATH,
            save_predictions=True,
            save_metrics=True,
            max_samples=50
        )
    ]
    
    # Train
    print("\nStep 5: Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=MEMORY_CONFIG['training_batch_size'],
        epochs=MEMORY_CONFIG['max_epochs'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model weights
    final_weights_path = os.path.join(RESULTS_PATH, f"transunet_final_{modality}.weights.h5")
    model.save_weights(final_weights_path)
    print(f"\nFinal model weights saved to: {final_weights_path}")
    
    # Plot training history
    plot_training_history(history, modality=modality)
    
    return model, history


def plot_training_history(history, modality='unknown'):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Defensive key lookup
    hist_keys = history.history.keys()
    def get_key(pattern, default=None):
        matches = [k for k in hist_keys if pattern in k and 'val_' not in k]
        return matches[0] if matches else default
    
    loss_key = get_key('loss')
    dice_key = get_key('dice_coefficient')
    iou_key = get_key('iou_metric')
    acc_key = get_key('accuracy')
    
    # Loss
    if loss_key and loss_key in hist_keys:
        axes[0, 0].plot(history.history[loss_key], label='Train Loss')
        if f'val_{loss_key}' in hist_keys:
            axes[0, 0].plot(history.history[f'val_{loss_key}'], label='Val Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Dice Coefficient
    if dice_key and dice_key in hist_keys:
        axes[0, 1].plot(history.history[dice_key], label='Train Dice')
        if f'val_{dice_key}' in hist_keys:
            axes[0, 1].plot(history.history[f'val_{dice_key}'], label='Val Dice')
    axes[0, 1].set_title('Dice Coefficient')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Dice')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # IoU
    if iou_key and iou_key in hist_keys:
        axes[1, 0].plot(history.history[iou_key], label='Train IoU')
        if f'val_{iou_key}' in hist_keys:
            axes[1, 0].plot(history.history[f'val_{iou_key}'], label='Val IoU')
    axes[1, 0].set_title('IoU Metric')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Accuracy
    if acc_key and acc_key in hist_keys:
        axes[1, 1].plot(history.history[acc_key], label='Train Accuracy')
        if f'val_{acc_key}' in hist_keys:
            axes[1, 1].plot(history.history[f'val_{acc_key}'], label='Val Accuracy')
    axes[1, 1].set_title('Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(TRAIN_METRICS_PATH, f"transunet_training_history_{modality}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {plot_path}")
    plt.close()


# ============================================================================
# Evaluation and Visualization
# ============================================================================

def test_time_augmentation(model, image, num_augmentations=4):
    """
    Apply test-time augmentation (TTA) for more robust predictions
    Averages predictions from multiple augmented versions
    """
    predictions = []
    
    # Original prediction
    pred = model.predict(image[np.newaxis, ...], batch_size=1, verbose=0)
    predictions.append(pred[0])
    
    if num_augmentations > 1:
        # Horizontal flip
        flipped_h = np.flip(image, axis=1).copy()
        pred_h = model.predict(flipped_h[np.newaxis, ...], batch_size=1, verbose=0)
        pred_h = np.flip(pred_h[0], axis=1)
        predictions.append(pred_h)
    
    if num_augmentations > 2:
        # Vertical flip
        flipped_v = np.flip(image, axis=0).copy()
        pred_v = model.predict(flipped_v[np.newaxis, ...], batch_size=1, verbose=0)
        pred_v = np.flip(pred_v[0], axis=0)
        predictions.append(pred_v)
    
    if num_augmentations > 3:
        # Both flips
        flipped_hv = np.flip(np.flip(image, axis=0), axis=1).copy()
        pred_hv = model.predict(flipped_hv[np.newaxis, ...], batch_size=1, verbose=0)
        pred_hv = np.flip(np.flip(pred_hv[0], axis=0), axis=1)
        predictions.append(pred_hv)
    
    # Average all predictions
    return np.mean(predictions, axis=0)


def evaluate_model(model, X_test, y_test, modality='combined', use_tta=False):
    """Evaluate model on test set and save metrics to Excel and CSV"""
    print("\nEvaluating model on test set...")
    
    # Predict with optional TTA
    if use_tta:
        print("Using Test-Time Augmentation (TTA) for robust predictions...")
        y_pred = []
        for i in tqdm(range(len(X_test)), desc="TTA Prediction"):
            pred = test_time_augmentation(model, X_test[i], num_augmentations=4)
            y_pred.append(pred)
        y_pred = np.array(y_pred)
    else:
        y_pred = model.predict(X_test, batch_size=MEMORY_CONFIG['prediction_batch_size'], verbose=1)
    
    y_pred_binary = (y_pred > 0.35).astype(np.float32)
    
    # Calculate metrics per sample
    dice_scores = []
    iou_scores = []
    accuracies = []
    losses = []
    f1_scores = []
    precisions = []
    recalls = []
    specificities = []
    fprs = []
    fnrs = []
    gt_pixels_list = []
    pred_pixels_list = []
    
    print("\nCalculating per-sample metrics with conditional evaluation...")
    for i in tqdm(range(len(y_test)), desc="Computing metrics"):
        # Apply post-processing with 0.35 threshold
        # min_tumor_size=20 keeps small-tumor predictions instead of erasing them
        y_pred_processed = post_process_prediction(y_pred[i], min_tumor_size=20, threshold=0.35)
        y_pred_binary_processed = (y_pred_processed > 0.35).astype(np.float32)
        
        # Use conditional metrics that handle no-tumor cases properly
        dice, iou, f1 = calculate_conditional_metrics(
            y_test[i], y_pred_processed, y_pred_binary_processed
        )
        
        # Calculate accuracy - squeeze both to ensure shape compatibility
        y_true_squeezed = np.squeeze(y_test[i])  # Remove channel dimension if present
        y_pred_squeezed = np.squeeze(y_pred_binary_processed)  # Ensure 2D
        correct = np.sum((y_pred_squeezed == y_true_squeezed).astype(np.float32))
        total = y_true_squeezed.size
        accuracy = correct / total
        
        # Calculate additional clinical metrics
        y_true_flat = y_true_squeezed.flatten()
        y_pred_flat = y_pred_squeezed.flatten()
        
        tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
        tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
        fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
        fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
        tumor_pixels_pred = np.sum(y_pred_flat)
        
        # Precision (Positive Predictive Value)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall/Sensitivity: 1.0 only if BOTH GT and pred are empty (true negative),
        # 0.0 if GT is empty but pred is not (false positive), standard formula otherwise
        if (tp + fn) == 0:
            recall = 1.0 if tumor_pixels_pred == 0 else 0.0
        else:
            recall = tp / (tp + fn)
        
        # Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        
        # False Positive Rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        # False Negative Rate (Miss Rate)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        # Calculate loss using the same loss function used for training (combined_loss_improved)
        loss_tensor = combined_loss_improved(y_test[i:i+1], y_pred[i:i+1])
        if hasattr(loss_tensor, 'numpy'):
            loss_array = loss_tensor.numpy()
            loss_val = float(np.mean(loss_array))  # Take mean if array
        else:
            loss_val = float(loss_tensor)
        
        dice_scores.append(float(dice))
        iou_scores.append(float(iou))
        accuracies.append(float(accuracy))
        losses.append(float(loss_val))
        f1_scores.append(float(f1))
        precisions.append(float(precision))
        recalls.append(float(recall))
        specificities.append(float(specificity))
        fprs.append(float(fpr))
        fnrs.append(float(fnr))
        gt_pixels_list.append(int(np.sum(y_true_flat)))
        pred_pixels_list.append(int(tumor_pixels_pred))
    
    # Calculate summary statistics
    mean_dice = np.mean(dice_scores)
    std_dice = np.std(dice_scores)
    mean_iou = np.mean(iou_scores)
    std_iou = np.std(iou_scores)
    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)
    mean_loss = np.mean(losses)
    std_loss = np.std(losses)
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    mean_precision = np.mean(precisions)
    std_precision = np.std(precisions)
    mean_recall = np.mean(recalls)
    std_recall = np.std(recalls)
    mean_specificity = np.mean(specificities)
    std_specificity = np.std(specificities)
    mean_fpr = np.mean(fprs)
    std_fpr = np.std(fprs)
    mean_fnr = np.mean(fnrs)
    std_fnr = np.std(fnrs)
    
    print(f"\nTest Set Evaluation Results:")
    print(f"  Mean Loss: {mean_loss:.6f} ± {std_loss:.6f}")
    print(f"  Mean Dice Coefficient: {mean_dice:.6f} ± {std_dice:.6f}")
    print(f"  Mean F1 Score: {mean_f1:.6f} ± {std_f1:.6f}")
    print(f"  Mean IoU: {mean_iou:.6f} ± {std_iou:.6f}")
    print(f"  Mean Accuracy: {mean_accuracy:.6f} ± {std_accuracy:.6f}")
    print(f"  Mean Precision: {mean_precision:.6f} ± {std_precision:.6f}")
    print(f"  Mean Recall/Sensitivity: {mean_recall:.6f} ± {std_recall:.6f}")
    print(f"  Mean Specificity: {mean_specificity:.6f} ± {std_specificity:.6f}")
    print(f"  Mean FPR: {mean_fpr:.6f} ± {std_fpr:.6f}")
    print(f"  Mean FNR: {mean_fnr:.6f} ± {std_fnr:.6f}")
    
    # Save detailed per-sample metrics
    test_metrics_df = pd.DataFrame({
        'Sample': range(1, len(y_test) + 1),
        'Loss': losses,
        'Dice_Coefficient': dice_scores,
        'F1_Score': f1_scores,
        'IoU': iou_scores,
        'Accuracy': accuracies,
        'Precision': precisions,
        'Recall': recalls,
        'Specificity': specificities,
        'FPR': fprs,
        'FNR': fnrs,
        'GT_Pixels': gt_pixels_list,
        'Pred_Pixels': pred_pixels_list
    })
    
    # Save to CSV
    csv_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_slice_wise_{modality}.csv")
    test_metrics_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved detailed test metrics to CSV: {csv_path}")
    
    # Save to Excel with formatting
    excel_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_{modality}.xlsx")
    save_test_metrics_to_excel(test_metrics_df, excel_path, mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy, 
                                std_loss, std_dice, std_f1, std_iou, std_accuracy)
    
    # Save summary statistics
    summary_df = pd.DataFrame({
        'Metric': ['Loss', 'Dice Coefficient', 'F1 Score', 'IoU', 'Accuracy'],
        'Mean': [mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy],
        'Std Dev': [std_loss, std_dice, std_f1, std_iou, std_accuracy],
        'Min': [np.min(losses), np.min(dice_scores), np.min(f1_scores), np.min(iou_scores), np.min(accuracies)],
        'Max': [np.max(losses), np.max(dice_scores), np.max(f1_scores), np.max(iou_scores), np.max(accuracies)]
    })
    
    summary_csv_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_summary_{modality}.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"✓ Saved summary test metrics to CSV: {summary_csv_path}")
    
    return y_pred_binary, dice_scores, iou_scores, accuracies, test_metrics_df, summary_df


def evaluate_patient_wise(patient_images, patient_masks, patient_names, model, modality='t1ce'):
    """
    Evaluate model performance on a per-patient basis by aggregating slice-level predictions.

    Args:
        patient_images: List of patient image arrays (per-patient)
        patient_masks: List of patient mask arrays (per-patient)
        patient_names: List of patient IDs/names
        model: Trained model for predictions
        modality: Modality name for saving results
        use_tta: Whether to use test-time augmentation

    Returns:
        DataFrame with patient-wise metrics
    """
    print("\n" + "="*80)
    print(f"COMPUTING PATIENT-WISE METRICS - {modality.upper()}")
    print("="*80)

    patient_results = []

    for patient_idx, (patient_name, X_patient, y_patient) in enumerate(zip(patient_names, patient_images, patient_masks)):
        print(f"\nEvaluating Patient {patient_idx + 1}/{len(patient_names)}: {patient_name}")

        # Add channel dimension to masks
        y_patient = np.expand_dims(y_patient, axis=-1)

        n_slices = X_patient.shape[0]
        print(f"  Slices: {n_slices}")

        # Get predictions for this patient's slices
        y_pred_patient = model.predict(X_patient, batch_size=MEMORY_CONFIG['prediction_batch_size'], verbose=0)

        # Compute per-patient loss using the same loss function as training
        patient_losses = []
        for slice_idx in range(n_slices):
            loss_tensor = combined_loss_improved(
                y_patient[slice_idx:slice_idx+1], y_pred_patient[slice_idx:slice_idx+1]
            )
            if hasattr(loss_tensor, 'numpy'):
                patient_losses.append(float(np.mean(loss_tensor.numpy())))
            else:
                patient_losses.append(float(loss_tensor))
        patient_mean_loss = float(np.mean(patient_losses))

        # Compute metrics for each slice using post-processing and conditional logic
        slice_dice_scores = []
        slice_iou_scores = []
        slice_accuracies = []
        slice_precisions = []
        slice_recalls = []
        slice_specificities = []

        for slice_idx in range(n_slices):
            # Apply post-processing with consistent 0.35 threshold (same as slice-wise evaluation)
            # min_tumor_size=20 to avoid erasing genuine small tumors
            y_pred_processed = post_process_prediction(y_pred_patient[slice_idx], min_tumor_size=20, threshold=0.35)
            y_pred_binary_slice = (y_pred_processed > 0.35).astype(np.float32)

            y_true_slice = np.squeeze(y_patient[slice_idx])
            y_pred_slice_sq = np.squeeze(y_pred_binary_slice)

            # Use conditional logic (like calculate_conditional_metrics) instead of smoothed formula
            tumor_pixels_gt = np.sum(y_true_slice)
            tumor_pixels_pred = np.sum(y_pred_slice_sq)

            y_true_flat = y_true_slice.flatten()
            y_pred_flat = y_pred_slice_sq.flatten()
            intersection = np.sum(y_true_flat * y_pred_flat)
            union_sum = np.sum(y_true_flat) + np.sum(y_pred_flat)
            tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
            fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))

            if tumor_pixels_gt > 0:
                # Standard conditional metrics
                dice = (2.0 * intersection) / union_sum if union_sum > 0 else 0.0
                iou_denom = union_sum - intersection
                iou = intersection / iou_denom if iou_denom > 0 else 0.0
                tp = intersection
                fn = np.sum(y_true_flat * (1 - y_pred_flat))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            else:
                # No tumor in ground truth
                if tumor_pixels_pred == 0:
                    dice, iou, precision, recall = 1.0, 1.0, 1.0, 1.0
                else:
                    dice, iou, precision, recall = 0.0, 0.0, 0.0, 0.0

            # Specificity (True Negative Rate) — always computed
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0

            # Accuracy
            accuracy = np.mean(y_true_flat == y_pred_flat)

            slice_dice_scores.append(float(dice))
            slice_iou_scores.append(float(iou))
            slice_accuracies.append(float(accuracy))
            slice_precisions.append(float(precision))
            slice_recalls.append(float(recall))
            slice_specificities.append(float(specificity))

        # Aggregate metrics across slices for this patient
        patient_metrics = {
            'Patient_ID': patient_name,
            'Num_Slices': n_slices,
            'Mean_Loss': patient_mean_loss,
            'Mean_Dice': np.mean(slice_dice_scores),
            'Std_Dice': np.std(slice_dice_scores),
            'Min_Dice': np.min(slice_dice_scores),
            'Max_Dice': np.max(slice_dice_scores),
            'Mean_IoU': np.mean(slice_iou_scores),
            'Std_IoU': np.std(slice_iou_scores),
            'Mean_Accuracy': np.mean(slice_accuracies),
            'Mean_Precision': np.mean(slice_precisions),
            'Mean_Recall': np.mean(slice_recalls),
            'Mean_Specificity': np.mean(slice_specificities),
            'Std_Specificity': np.std(slice_specificities),
            'F1_Score': np.mean([2 * p * r / (p + r + 1e-7) for p, r in zip(slice_precisions, slice_recalls)]),
            'Failed_Slices': np.sum([d == 0 for d in slice_dice_scores]),
            'Failed_Slices_Percent': np.sum([d == 0 for d in slice_dice_scores]) / n_slices * 100,
            'Excellent_Slices': np.sum([d >= 0.9 for d in slice_dice_scores]),
            'Good_Slices': np.sum([(d >= 0.7) and (d < 0.9) for d in slice_dice_scores]),
            'Fair_Slices': np.sum([(d >= 0.5) and (d < 0.7) for d in slice_dice_scores]),
            'Poor_Slices': np.sum([(d > 0) and (d < 0.5) for d in slice_dice_scores]),
        }

        patient_results.append(patient_metrics)

        print(f"  Mean Dice: {patient_metrics['Mean_Dice']:.4f} ± {patient_metrics['Std_Dice']:.4f}")
        print(f"  Mean IoU: {patient_metrics['Mean_IoU']:.4f}")
        print(f"  Failed Slices: {patient_metrics['Failed_Slices']}/{n_slices} ({patient_metrics['Failed_Slices_Percent']:.1f}%)")

    # Create DataFrame
    patient_df = pd.DataFrame(patient_results)

    # Save to CSV
    csv_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_patient_wise_{modality}.csv")
    patient_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved patient-wise metrics to: {csv_path}")

    # Print summary statistics
    print("\n" + "="*80)
    print(f"PATIENT-WISE SUMMARY - {modality.upper()}")
    print("="*80)
    print(f"Total Patients: {len(patient_results)}")
    print(f"Mean Dice (across patients): {patient_df['Mean_Dice'].mean():.4f} ± {patient_df['Mean_Dice'].std():.4f}")
    print(f"Mean IoU (across patients): {patient_df['Mean_IoU'].mean():.4f} ± {patient_df['Mean_IoU'].std():.4f}")
    print(f"Mean F1 (across patients): {patient_df['F1_Score'].mean():.4f} ± {patient_df['F1_Score'].std():.4f}")
    print(f"\nPatients with Mean Dice >= 0.9: {np.sum(patient_df['Mean_Dice'] >= 0.9)} ({np.sum(patient_df['Mean_Dice'] >= 0.9)/len(patient_results)*100:.1f}%)")
    print(f"Patients with Mean Dice >= 0.7: {np.sum(patient_df['Mean_Dice'] >= 0.7)} ({np.sum(patient_df['Mean_Dice'] >= 0.7)/len(patient_results)*100:.1f}%)")
    print(f"Patients with Mean Dice < 0.5: {np.sum(patient_df['Mean_Dice'] < 0.5)} ({np.sum(patient_df['Mean_Dice'] < 0.5)/len(patient_results)*100:.1f}%)")
    print(f"\nAverage failed slices per patient: {patient_df['Failed_Slices'].mean():.1f} ({patient_df['Failed_Slices_Percent'].mean():.1f}%)")
    print("="*80)

    # Save summary
    summary_data = {
        'Metric': [
            'Total Patients',
            'Mean Dice (Patient-Avg)',
            'Std Dice (Patient-Avg)',
            'Mean IoU (Patient-Avg)',
            'Mean F1 (Patient-Avg)',
            'Patients Dice >= 0.9',
            'Patients Dice >= 0.7',
            'Patients Dice < 0.5',
            'Avg Failed Slices per Patient',
            'Avg Failed Slices %',
        ],
        'Value': [
            len(patient_results),
            f"{patient_df['Mean_Dice'].mean():.4f}",
            f"{patient_df['Mean_Dice'].std():.4f}",
            f"{patient_df['Mean_IoU'].mean():.4f}",
            f"{patient_df['F1_Score'].mean():.4f}",
            f"{np.sum(patient_df['Mean_Dice'] >= 0.9)} ({np.sum(patient_df['Mean_Dice'] >= 0.9)/len(patient_results)*100:.1f}%)",
            f"{np.sum(patient_df['Mean_Dice'] >= 0.7)} ({np.sum(patient_df['Mean_Dice'] >= 0.7)/len(patient_results)*100:.1f}%)",
            f"{np.sum(patient_df['Mean_Dice'] < 0.5)} ({np.sum(patient_df['Mean_Dice'] < 0.5)/len(patient_results)*100:.1f}%)",
            f"{patient_df['Failed_Slices'].mean():.1f}",
            f"{patient_df['Failed_Slices_Percent'].mean():.1f}%",
        ]
    }

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_patient_wise_summary_{modality}.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"✓ Saved patient-wise summary to: {summary_csv_path}")

    return patient_df


def save_test_metrics_to_excel(df, filepath, mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy, 
                                std_loss, std_dice, std_f1, std_iou, std_accuracy):
    """Save test metrics to Excel with formatting"""
    try:
        wb = Workbook()
        ws = wb.active
        ws.title = "Test Metrics"
        
        # Title
        ws.merge_cells('A1:F1')
        title_cell = ws['A1']
        title_cell.value = "TransUNet - Test Set Evaluation Metrics"
        title_cell.font = Font(size=14, bold=True, color="FFFFFF")
        title_cell.alignment = Alignment(horizontal='center', vertical='center')
        title_cell.fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        
        # Summary statistics
        ws['A3'] = "Summary Statistics"
        ws['A3'].font = Font(bold=True, size=12)
        ws['A3'].fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
        
        ws['A4'] = "Metric"
        ws['B4'] = "Mean"
        ws['C4'] = "Std Dev"
        for cell in [ws['A4'], ws['B4'], ws['C4']]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color='E8E8E8', end_color='E8E8E8', fill_type='solid')
        
        ws['A5'] = "Loss"
        ws['B5'] = mean_loss
        ws['C5'] = std_loss
        ws['A6'] = "Dice Coefficient"
        ws['B6'] = mean_dice
        ws['C6'] = std_dice
        ws['A7'] = "F1 Score"
        ws['B7'] = mean_f1
        ws['C7'] = std_f1
        ws['A8'] = "IoU"
        ws['B8'] = mean_iou
        ws['C8'] = std_iou
        ws['A9'] = "Accuracy"
        ws['B9'] = mean_accuracy
        ws['C9'] = std_accuracy
        
        # Format summary numbers
        for row in range(5, 10):
            for col in ['B', 'C']:
                ws[f'{col}{row}'].number_format = '0.000000'
        
        # Per-sample metrics header
        ws['A11'] = "Per-Sample Metrics"
        ws['A11'].font = Font(bold=True, size=12)
        ws['A11'].fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
        
        # Headers for detailed metrics
        header_row = 12
        for col_idx, header in enumerate(df.columns, 1):
            cell = ws.cell(row=header_row, column=col_idx)
            cell.value = header.replace('_', ' ')
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color='E8E8E8', end_color='E8E8E8', fill_type='solid')
            cell.alignment = Alignment(horizontal='center')
        
        # Data rows
        for row_idx, (_, row_data) in enumerate(df.iterrows(), header_row + 1):
            for col_idx, value in enumerate(row_data, 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                if isinstance(value, (float, np.floating)):
                    cell.value = float(value)
                    cell.number_format = '0.000000'
                else:
                    cell.value = value
                cell.alignment = Alignment(horizontal='center')
        
        # Adjust column widths
        for col in ['A', 'B', 'C', 'D', 'E', 'F']:
            ws.column_dimensions[col].width = 20
        
        wb.save(filepath)
        print(f"✓ Saved detailed test metrics to Excel: {filepath}")
        
    except Exception as e:
        print(f"✗ Error saving test metrics to Excel: {e}")
        import traceback
        traceback.print_exc()


def visualize_predictions(X_test, y_test, y_pred, dice_scores, num_samples=5, modality='t1ce'):
    """
    Visualize model predictions with rich color overlays and per-slice metrics.
    Automatically selects the Best, Median, and Worst slices based on Dice scores.
    
    Layout (5 panels):
      [Brain + GT overlay] [Brain + Pred overlay] [Contour comparison] [Prob heatmap] [Difference map]
    
    GT is shown in green, Prediction in red, overlap in yellow.
    Dice and IoU scores are printed on each figure.
    """
    if dice_scores is not None and len(dice_scores) >= 3:
        sorted_indices = np.argsort(dice_scores)
        worst_idx = sorted_indices[0]
        best_idx = sorted_indices[-1]
        median_idx = sorted_indices[len(sorted_indices)//2]
        
        # Avoid duplicates in random selection
        avail_indices = [i for i in range(len(X_test)) if i not in (best_idx, median_idx, worst_idx)]
        n_random = min(len(avail_indices), max(0, num_samples - 3))
        random_indices = np.random.choice(avail_indices, n_random, replace=False) if n_random > 0 else []
        
        indices = [best_idx, median_idx, worst_idx] + list(random_indices)
        categories = ['Best', 'Median', 'Worst'] + ['Random'] * len(random_indices)
    else:
        indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
        categories = ['Random'] * len(indices)

    for idx, category in zip(indices, categories):
        brain = X_test[idx, :, :, 0]  # 2D grayscale brain slice
        gt_mask = np.squeeze(y_test[idx])  # 2D binary GT
        prob_map = np.squeeze(y_pred[idx])  # 2D probability map (raw sigmoid output)
        
        # Post-process the prediction (same as evaluation)
        pred_processed = post_process_prediction(y_pred[idx], min_tumor_size=20, threshold=0.5)
        pred_mask = np.squeeze(pred_processed)  # 2D binary prediction
        
        # ── Per-slice metrics ──────────────────────────────────────────────────────
        gt_f = gt_mask.flatten()
        pr_f = pred_mask.flatten()
        intersection = np.sum(gt_f * pr_f)
        union = np.sum(gt_f) + np.sum(pr_f)
        if np.sum(gt_f) > 0:
            slice_dice = (2.0 * intersection) / union if union > 0 else 0.0
            slice_iou  = intersection / (union - intersection) if (union - intersection) > 0 else 0.0
        else:
            slice_dice = 1.0 if np.sum(pr_f) == 0 else 0.0
            slice_iou  = slice_dice
        
        # ── Build RGB overlays ─────────────────────────────────────────────────────
        # Normalise brain to 0-1 for display
        brain_norm = (brain - brain.min()) / (brain.max() - brain.min() + 1e-8)
        brain_rgb  = np.stack([brain_norm, brain_norm, brain_norm], axis=-1)  # H×W×3
        
        # GT overlay: green channel for ground truth
        gt_overlay = brain_rgb.copy()
        gt_overlay[gt_mask > 0, 0] = 0.0   # suppress red
        gt_overlay[gt_mask > 0, 1] = 0.9   # bright green
        gt_overlay[gt_mask > 0, 2] = 0.2
        
        # Prediction overlay: red channel for prediction
        pred_overlay = brain_rgb.copy()
        pred_overlay[pred_mask > 0, 0] = 0.9   # bright red
        pred_overlay[pred_mask > 0, 1] = 0.2
        pred_overlay[pred_mask > 0, 2] = 0.2
        
        # Contour comparison overlay on brain:
        # GT → green contour, Pred → red contour, overlap → yellow fill
        contour_img = brain_rgb.copy()
        overlap  = (gt_mask > 0) & (pred_mask > 0)
        gt_only  = (gt_mask > 0) & (pred_mask == 0)
        pred_only= (gt_mask == 0) & (pred_mask > 0)
        # Fill areas
        contour_img[overlap,  :] = [1.0, 1.0, 0.0]   # yellow  – true positive
        contour_img[gt_only,  :] = [0.0, 1.0, 0.3]   # green   – false negative (missed)
        contour_img[pred_only,:] = [1.0, 0.2, 0.2]   # red     – false positive
        
        # Difference map: |GT - Pred|
        diff_map = np.abs(gt_mask.astype(float) - pred_mask.astype(float))
        
        # ── Plot ──────────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        fig.patch.set_facecolor('#0d0d0d')
        
        titles = [
            f'Input ({modality.upper()})',
            'GT Overlay (green)',
            'Prediction Overlay (red)',
            'Overlap Map\n(yellow=TP, green=FN, red=FP)',
            'Prob. Heatmap',
        ]
        images = [brain_norm, gt_overlay, pred_overlay, contour_img, prob_map]
        cmaps  = ['gray', None, None, None, 'hot']
        
        for ax, img, title, cmap in zip(axes, images, titles, cmaps):
            if cmap is not None:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title, color='white', fontsize=9, pad=4)
            ax.axis('off')
            ax.set_facecolor('#0d0d0d')
            for spine in ax.spines.values():
                spine.set_edgecolor('#444444')
        
        # Metrics annotation at the bottom of the figure
        fig.text(
            0.5, 0.01,
            f'[{category} Case]  Slice #{idx}  |  Dice: {slice_dice:.4f}  |  IoU: {slice_iou:.4f}  '
            f'|  GT pixels: {int(np.sum(gt_mask))}  |  Pred pixels: {int(np.sum(pred_mask))}',
            ha='center', va='bottom', color='#cccccc', fontsize=10,
            bbox=dict(facecolor='#1a1a1a', edgecolor='#444', boxstyle='round,pad=0.4')
        )
        
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        save_path = os.path.join(SEGMENTED_IMAGES_PATH, f"prediction_sample_{modality}_{category}_{idx}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Saved visualization: {save_path}  (Dice={slice_dice:.4f}, IoU={slice_iou:.4f})")
        plt.close()


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main execution function - Train and evaluate separate models for T1CE and FLAIR"""
    print("\n" + "=" * 80)
    print("TRANSUNET BRAIN TUMOR SEGMENTATION - SEPARATE MODALITIES")
    print("=" * 80)
    print(f"Start Time: {datetime.datetime.now()}")
    print(f"Initial Memory Usage: {get_memory_usage():.2f} MB")

    modalities = ['t1ce', 'flair', 'combined']
    results = {}

    try:
        for modality in modalities:
            print(f"\n{'=' * 80}")
            print(f"PROCESSING {modality.upper()} MODALITY")
            print(f"{'=' * 80}")

            # Train model for this modality or load existing weights
            best_weights = os.path.join(RESULTS_PATH, f"transunet_best_{modality}.weights.h5")
            if os.path.exists(best_weights):
                print(f"\nFound existing weights for {modality.upper()} at {best_weights}. Skipping training!")
                model = create_transunet(config=TRANSUNET_CONFIG, modality=modality)
                model.load_weights(best_weights)
                history = None
            else:
                model, history = train_transunet(modality=modality)

            # Load test data for this modality
            print("\n" + "=" * 80)
            print(f"TESTING TRANSUNET MODEL - {modality.upper()}")
            print("=" * 80)

            print(f"\nLoading test dataset for {modality.upper()}...")
            patient_images, patient_masks, patient_names = load_dataset(
                DATA_PATH,
                max_patients=50,
                max_slices_per_patient=MEMORY_CONFIG['max_slices_evaluation'],
                modality=modality
            )

            # Concatenate per-patient lists into single arrays for slice-wise evaluation
            X_test = np.concatenate(patient_images, axis=0)
            y_test = np.concatenate(patient_masks, axis=0)
            y_test = np.expand_dims(y_test, axis=-1)

            print(f"Test set: {X_test.shape[0]} slices from {len(patient_images)} patients")

            # 1. SLICE-WISE EVALUATION
            print("\n" + "=" * 80)
            print(f"SLICE-WISE EVALUATION - {modality.upper()}")
            print("=" * 80)
            # Evaluate with optional TTA
            print(f"\nTest-Time Augmentation (TTA): {'Enabled' if INFERENCE_CONFIG['use_tta'] else 'Disabled'}")
            print(f"Post-Processing: {'Enabled' if INFERENCE_CONFIG['post_process'] else 'Disabled'}")
            y_pred, dice_scores, iou_scores, accuracies, slice_df, slice_summary_df = evaluate_model(
                model, X_test, y_test, modality=modality, use_tta=INFERENCE_CONFIG['use_tta']
            )

            # 2. PATIENT-WISE EVALUATION
            patient_df = evaluate_patient_wise(
                patient_images, patient_masks, patient_names,
                model, modality=modality
            )

            # --- COMBINE SLICE AND PATIENT RESULTS INTO ONE EXCEL FILE ---
            combined_excel_path = os.path.join(TEST_METRICS_PATH, f"transunet_test_results_combined_{modality}.xlsx")
            with pd.ExcelWriter(combined_excel_path, engine='openpyxl') as writer:
                slice_df.to_excel(writer, sheet_name='Slice_Wise', index=False)
                patient_df.to_excel(writer, sheet_name='Patient_Wise', index=False)
                slice_summary_df.to_excel(writer, sheet_name='Slice_Summary', index=False)
            print(f"✓ Saved fully combined test results for {modality.upper()} to: {combined_excel_path}")

            # Store results for this modality
            results[modality] = {
                'model': model,
                'history': history,
                'X_test': X_test,
                'y_test': y_test,
                'y_pred': y_pred,
                'dice_scores': dice_scores,
                'iou_scores': iou_scores,
                'accuracies': accuracies,
                'patient_results': patient_df  # Add patient-wise results
            }

            # Visualize (passing dice_scores so it can find best/median/worst)
            visualize_predictions(X_test, y_test, y_pred, dice_scores, num_samples=5, modality=modality)

            # Clear GPU memory before next modality
            if tf.config.list_physical_devices('GPU'):
                tf.keras.backend.clear_session()
                gc.collect()

        # Print comparison summary
        print("\n" + "=" * 80)
        print("RESULTS COMPARISON - T1CE vs FLAIR")
        print("=" * 80)
        for modality in modalities:
            print(f"\n{modality.upper()} Results:")
            print(f"  SLICE-WISE:")
            print(f"    Mean Dice: {np.mean(results[modality]['dice_scores']):.4f}")
            print(f"    Mean IoU:  {np.mean(results[modality]['iou_scores']):.4f}")
            print(f"    Mean Accuracy: {np.mean(results[modality]['accuracies']):.4f}")
            print(f"  PATIENT-WISE:")
            print(f"    Mean Dice: {results[modality]['patient_results']['Mean_Dice'].mean():.4f}")
            print(f"    Mean IoU:  {results[modality]['patient_results']['Mean_IoU'].mean():.4f}")
            print(f"    Mean F1:   {results[modality]['patient_results']['F1_Score'].mean():.4f}")
            print(f"    Patients Dice >= 0.7: {np.sum(results[modality]['patient_results']['Mean_Dice'] >= 0.7)} / {len(results[modality]['patient_results'])}")


        print("\n" + "=" * 80)
        print("TRAINING AND EVALUATION COMPLETE!")
        print("=" * 80)
        print(f"End Time: {datetime.datetime.now()}")
        print(f"Final Memory Usage: {get_memory_usage():.2f} MB")
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        gc.collect()
        if tf.config.list_physical_devices('GPU'):
            tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
