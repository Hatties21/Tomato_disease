from tensorflow.keras.utils import get_file

# Đây là link tải chính xác của weights MobileNetV2
origin = 'https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5'

path = get_file('mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5', origin=origin)
print(f"Model weights cached at: {path}")
