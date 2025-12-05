import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D

# ==== (0) THREADING cho CPU và disable XLA nếu memory hạn chế ====
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)
# tắt XLA nếu muốn tiết kiệm memory
# tf.config.optimizer.set_jit(False)

# ==== (1) Mixed‐precision chỉ khi có GPU ====
if tf.config.list_physical_devices('GPU'):
    from tensorflow.keras import mixed_precision
    mixed_precision.set_global_policy('mixed_float16')

# ==== (2) ĐƯỜNG DẪN FILE & THƯ MỤC ====
csv_path = r'C:\Do_An_Tot_Nghiep\data\Data_Entry_2017.csv'
data_dir = r'C:\Do_An_Tot_Nghiep\data\images_001\images'

# ==== (3) ĐỌC CSV & TẠO MULTI‐HOT LABELS ====
df = pd.read_csv(csv_path)
classes = [
    'Atelectasis','Cardiomegaly','Effusion','Infiltration',
    'Mass','Nodule','Pneumonia','Pneumothorax',
    'Consolidation','Edema','Emphysema','Fibrosis',
    'Pleural_Thickening','Hernia'
]
all_labels = classes + ['No Finding']

def make_multihot(s):
    labels = s.split('|')
    return [int(lbl in labels) for lbl in all_labels]

df['label_array'] = df['Finding Labels'].apply(make_multihot).apply(np.array)
df['Path'] = df['Image Index'].str.strip()

# ==== (4) SHUFFLE & SPLIT ====
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
n = len(df)
n_train = int(0.7 * n)
n_val   = int(0.2 * n)

train_df = df.iloc[:n_train].copy()
val_df   = df.iloc[n_train:n_train+n_val].copy()

train_paths  = train_df['Path'].values
train_labels = np.stack(train_df['label_array'].values)
val_paths    = val_df['Path'].values
val_labels   = np.stack(val_df['label_array'].values)

# ==== (5) THÔNG SỐ PIPELINE GIẢM TẢI ====
IMG_SIZE = (160, 160)       # giảm độ phân giải
BATCH    = 16               # batch nhỏ hơn để giảm memory
NUM_PARALLEL = 4            # số luồng I/O/augment

# ==== (6) HÀM DECODE & RESIZE ====
def decode_fn(fn, label):
    path = tf.strings.join([data_dir, fn], separator=os.sep)
    img  = tf.io.read_file(path)
    img  = tf.image.decode_jpeg(img, channels=3)
    img  = tf.image.resize(img, IMG_SIZE)
    img  = img / 255.0
    return img, label

# ==== (7) HÀM AUGMENT NHẸ ====
def augment_fn(img, label):
    img = tf.image.random_flip_left_right(img)
    return img, label

# ==== (8) XÂY DỰNG DATASET KHÔNG CACHE ====  
train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
      .shuffle(buffer_size=5_000)
      .map(decode_fn, num_parallel_calls=NUM_PARALLEL)
      .map(augment_fn, num_parallel_calls=NUM_PARALLEL)
      .batch(BATCH)
      .prefetch(1)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
      .map(decode_fn, num_parallel_calls=NUM_PARALLEL)
      .batch(BATCH)
      .prefetch(1)
)

# ==== (9) XÂY MODEL ====
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
x = GlobalAveragePooling2D()(base.output)
x = Dense(128, activation='relu')(x)
out = Dense(len(all_labels), activation='sigmoid', dtype='float32')(x)

model = Model(inputs=base.input, outputs=out)
for layer in base.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(multi_label=True)]
)

# ==== (10) TRAIN & SAVE ====
history = model.fit(
    train_ds,
    epochs=20,
    validation_data=val_ds
)

model.save('lung_model.keras')
print("Đã lưu lung_model.keras")
