# Edge & Mobile Deployment Strategy

To deploy this pipeline to a mobile app (iOS/Android) ensuring privacy and offline capability, we must optimize for size, latency, and memory footprint.

## Deployment Approach
1. **Model Conversion:** We will convert our scikit-learn/XGBoost models to **ONNX (Open Neural Network Exchange)** or use **CoreML / TensorFlow Lite**.
2. **On-Device Execution:** By running inferences purely on the client device, we guarantee zero latency for the user and maintain strict data privacy (user journal entries never hit the cloud).

## Optimizations & Tradeoffs
* **Latency vs. Complexity:** TF-IDF + Random Forest evaluates in milliseconds on modern smartphones. However, it lacks deep semantic understanding.
* **Upgrading to an SLM (Small Language Model):** If we upgrade to a mobile-friendly SLM (e.g., MobileBERT or a quantized 1B parameter model), model size increases from ~2MB to ~100MB+. 
* **Quantization:** If using neural networks, we will apply INT8 quantization to reduce model size by 4x with minimal accuracy loss.

## Handling Edge Cases Offline
If inputs are contradictory or confidence is low (`uncertain_flag = 1`), the on-device logic will fallback to a safe, default intervention (e.g., "Take a 2-minute breathing pause") rather than making a high-risk recommendation.