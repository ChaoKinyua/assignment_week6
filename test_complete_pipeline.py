import numpy as np
import os
import sys
import time
from pathlib import Path

def test_data_pipeline():
    """Test data loading"""
    print("\n1️⃣  TESTING DATA PIPELINE")
    print("-" * 50)
    
    required_files = [
        'data/processed/images.npy',
        'data/processed/labels.npy',
        'data/processed/label_map.npy'
    ]
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - MISSING")
            return False
    
    return True

def test_model_training():
    """Test trained model"""
    print("\n2️⃣  TESTING TRAINED MODEL")
    print("-" * 50)
    
    if os.path.exists('models/recyclables_classifier.h5'):
        print("✅ Model trained and saved")
        size_mb = os.path.getsize('models/recyclables_classifier.h5') / (1024*1024)
        print(f"   Size: {size_mb:.2f} MB")
        return True
    else:
        print("❌ Model not found")
        return False

def test_tflite_conversion():
    """Test TFLite model"""
    print("\n3️⃣  TESTING TFLITE CONVERSION")
    print("-" * 50)
    
    if os.path.exists('models/recyclables_classifier.tflite'):
        print("✅ TFLite model created")
        size_kb = os.path.getsize('models/recyclables_classifier.tflite') / 1024
        print(f"   Size: {size_kb:.2f} KB")
        
        # Test loading
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path='models/recyclables_classifier.tflite')
            interpreter.allocate_tensors()
            print("✅ TFLite model loads successfully")
            return True
        except Exception as e:
            print(f"❌ Error loading TFLite: {e}")
            return False
    else:
        print("❌ TFLite model not found")
        return False

def test_inference():
    """Test inference speed"""
    print("\n4️⃣  TESTING INFERENCE SPEED")
    print("-" * 50)
    
    try:
        import tensorflow as tf
        from PIL import Image
        
        interpreter = tf.lite.Interpreter(model_path='models/recyclables_classifier.tflite')
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Create dummy input
        input_data = np.random.rand(1, 224, 224, 3).astype('float32')
        
        # Warmup
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Timed inference
        times = []
        for _ in range(10):
            start = time.time()
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            times.append((time.time() - start) * 1000)
        
        avg_time = np.mean(times)
        print(f"✅ Average inference time: {avg_time:.2f} ms")
        print(f"   Min: {np.min(times):.2f} ms")
        print(f"   Max: {np.max(times):.2f} ms")
        
        if avg_time < 200:
            print("✅ Inference speed acceptable for edge deployment")
            return True
        else:
            print("⚠️  Inference speed may be slow for real-time")
            return False
    
    except Exception as e:
        print(f"❌ Error testing inference: {e}")
        return False

def test_report():
    """Test report generation"""
    print("\n5️⃣  TESTING REPORT GENERATION")
    print("-" * 50)
    
    if os.path.exists('reports/EDGE_AI_TECHNICAL_REPORT.md'):
        print("✅ Technical report generated")
        return True
    else:
        print("❌ Report not found")
        return False

def run_all_tests():
    """Run all tests"""
    print("="*50)
    print("EDGE AI - COMPLETE VALIDATION")
    print("="*50)
    
    tests = [
        ("Data Pipeline", test_data_pipeline),
        ("Model Training", test_model_training),
        ("TFLite Conversion", test_tflite_conversion),
        ("Inference Speed", test_inference),
        ("Report Generation", test_report)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ Error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED - READY FOR DEPLOYMENT!")
        return True
    else:
        print("\n⚠️  Some tests failed - review above")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)