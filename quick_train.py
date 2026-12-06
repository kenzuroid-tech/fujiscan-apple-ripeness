"""Quick training script with minimal overhead"""
import sys
import os

# Set path
sys.path.insert(0, os.path.dirname(__file__))

print("="*60)
print("QUICK TRAIN - Apple Ripeness Model")
print("="*60)

try:
    print("\n[1/5] Importing modules...")
    from src.model_training import train_knn_model
    
    print("[2/5] Starting training with optimized settings...")
    print("      - Noise injection: σ=0.015")
    print("      - CV: 3-fold (faster)")
    print("      - K candidates: 5, 7 only")
    print("")
    
    result = train_knn_model(
        add_feature_noise=True,
        noise_std=0.015
    )
    
    print("\n" + "="*60)
    print("✓ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Best K: {result['best_k']}")
    print(f"Weights: {result['best_weights']}")
    print(f"Test Accuracy: {result['best_evaluation']['accuracy']*100:.2f}%")
    print(f"CV F1-Macro: {result['cv_best_f1_macro']*100:.2f}%")
    print("="*60)
    
except KeyboardInterrupt:
    print("\n\n[!] Training dibatalkan oleh user")
    sys.exit(1)
    
except Exception as e:
    print(f"\n\n[ERROR] Training gagal: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
