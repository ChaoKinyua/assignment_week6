import tensorflow as tf
import numpy as np
import os
import keras

def convert_to_tflite(model_path, output_path):
    """Convert Keras model to TensorFlow Lite"""
    print("Converting model to TensorFlow Lite...")
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimization options
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"✓ Conversion complete: {output_path}")
    
    # Get file size
    original_size = os.path.getsize(model_path) / (1024*1024)
    tflite_size = os.path.getsize(output_path) / (1024*1024)
    compression = (1 - tflite_size/original_size) * 100
    
    print(f"\nModel Sizes:")
    print(f"  Original (H5):    {original_size:.2f} MB")
    print(f"  TensorFlow Lite:  {tflite_size:.2f} MB")
    print(f"  Compression:      {compression:.1f}%")
    
    return tflite_model

def quantize_model(model_path, output_path, train_data):
    """Quantize model for edge deployment"""
    print("\nQuantizing model (for even smaller size)...")
    
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Converter with quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Full integer quantization
    def representative_dataset():
        for i in range(100):
            yield [train_data[i:i+1]]
    
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    
    # Convert
    quantized_model = converter.convert()
    # Ensure we have a bytes-like object for writing
    quantized_bytes = bytes(quantized_model)
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(quantized_bytes)
    
    print(f"✓ Quantization complete: {output_path}")
    
    # Get file size
    quantized_size = os.path.getsize(output_path) / (1024*1024)
    print(f"  Quantized size: {quantized_size:.2f} MB")
    
    return quantized_bytes

def test_tflite_model(tflite_path, test_images, test_labels, label_map):
    """Test TFLite model inference"""
    print("\nTesting TensorFlow Lite model...")
    
    # Load TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    
    # Test on sample images
    correct = 0
    total = min(len(test_images), 100)  # Test on 100 images
    
    for i in range(total):
        # Prepare input
        input_data = np.expand_dims(test_images[i], axis=0).astype('float32')
        
        # Set input
        interpreter.set_tensor(input_details[0]['index'], input_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        prediction = np.argmax(output_data)
        
        if prediction == test_labels[i]:
            correct += 1
    
    accuracy = correct / total
    print(f"\n✓ TFLite Model Accuracy: {accuracy*100:.2f}%")
    print(f"  Tested on: {total} images")
    
    return accuracy

def main():
    print("="*50)
    print("TENSORFLOW LITE CONVERSION")
    print("="*50 + "\n")
    
    # Paths
    h5_model = 'models/recyclables_classifier.h5'
    tflite_model = 'models/recyclables_classifier.tflite'
    quantized_model = 'models/recyclables_classifier_quantized.tflite'
    
    # Check if model exists
    if not os.path.exists(h5_model):
        print(f"ERROR: Model not found at {h5_model}")
        print("Please run: python src/model_trainer.py first")
        return
    
    # Convert to TFLite
    convert_to_tflite(h5_model, tflite_model)
    
    # Load test data
    test_images = np.load('data/processed/images.npy')[-159:]  # Last 159 as test
    test_labels = np.load('data/processed/labels.npy')[-159:]
    
    # Test TFLite model
    accuracy = test_tflite_model(tflite_model, test_images, test_labels, {})
    
    print("\n" + "="*50)
    print("✓ CONVERSION COMPLETE")
    print("="*50)
    print("\nDeployment files ready:")
    print(f"  ✓ {tflite_model}")
    print(f"\nNext: Deploy to Raspberry Pi or Mobile!")

if __name__ == "__main__":
    main()