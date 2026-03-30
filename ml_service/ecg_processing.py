"""
ECG Signal Preprocessing Pipeline

This module provides comprehensive ECG signal preprocessing capabilities including:
- Signal loading from PTB-XL dataset
- Baseline wander removal using high-pass filtering
- Noise reduction using wavelet denoising
- Signal normalization (z-score)
- Resampling and segmentation

Author: Advanced Cardiopulmonary Diagnosis System
Date: 2026-01-27
"""

import numpy as np
import wfdb
from scipy import signal
from scipy.signal import butter, filtfilt, resample
import pywt
from typing import Tuple, Optional, Dict
import os
import sys

# Handle imports for both direct execution and module import
try:
    from ml_service.logger import logging
    from ml_service.exceptions import MLServiceException as CustomException
except ImportError:
    from logger import logging
    from exceptions import MLServiceException as CustomException


class ECGPreprocessor:
    """
    Comprehensive ECG signal preprocessing for PTB-XL dataset
    
    Handles 12-lead ECG signals with various preprocessing steps:
    - Baseline wander removal
    - Noise reduction
    - Normalization
    - Resampling
    """
    
    def __init__(
        self,
        target_sampling_rate: int = 100,
        target_length: int = 1000,
        highpass_cutoff: float = 0.5,
        lowpass_cutoff: float = 40.0,
        wavelet: str = 'db4',
        wavelet_level: int = 9
    ):
        """
        Initialize ECG preprocessor
        
        Args:
            target_sampling_rate: Target sampling rate in Hz (default: 100Hz)
            target_length: Target signal length in samples (default: 1000)
            highpass_cutoff: High-pass filter cutoff frequency in Hz (default: 0.5Hz)
            lowpass_cutoff: Low-pass filter cutoff frequency in Hz (default: 40Hz)
            wavelet: Wavelet type for denoising (default: 'db4')
            wavelet_level: Wavelet decomposition level (default: 9)
        """
        self.target_sampling_rate = target_sampling_rate
        self.target_length = target_length
        self.highpass_cutoff = highpass_cutoff
        self.lowpass_cutoff = lowpass_cutoff
        self.wavelet = wavelet
        self.wavelet_level = wavelet_level
        
        logging.info(f"ECGPreprocessor initialized with target_sampling_rate={target_sampling_rate}Hz, "
                    f"target_length={target_length} samples")
    
    def load_ecg_signal(
        self,
        record_path: str,
        sampling_rate: int = 100
    ) -> Tuple[np.ndarray, int]:
        """
        Load ECG signal from PTB-XL dataset
        
        Args:
            record_path: Path to ECG record (without extension)
            sampling_rate: Sampling rate to load (100 or 500 Hz)
            
        Returns:
            Tuple of (signal_data, actual_sampling_rate)
            signal_data shape: (num_samples, 12) for 12 leads
        """
        try:
            # Load WFDB record
            record = wfdb.rdrecord(record_path)
            
            # Get signal data (num_samples x 12 leads)
            signal_data = record.p_signal
            actual_sampling_rate = record.fs
            
            logging.info(f"Loaded ECG signal from {record_path}: "
                        f"shape={signal_data.shape}, fs={actual_sampling_rate}Hz")
            
            return signal_data, actual_sampling_rate
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def remove_baseline_wander(
        self,
        signal_data: np.ndarray,
        sampling_rate: int
    ) -> np.ndarray:
        """
        Remove baseline wander using high-pass Butterworth filter
        
        Baseline wander is low-frequency noise (<0.5Hz) caused by:
        - Patient respiration
        - Body movement
        - Electrode contact issues
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Filtered signal with baseline wander removed
        """
        try:
            # Design high-pass Butterworth filter
            nyquist_freq = sampling_rate / 2.0
            normalized_cutoff = self.highpass_cutoff / nyquist_freq
            
            # 4th order Butterworth filter
            b, a = butter(4, normalized_cutoff, btype='high', analog=False)
            
            # Apply filter to each lead
            filtered_signal = np.zeros_like(signal_data)
            for lead_idx in range(signal_data.shape[1]):
                filtered_signal[:, lead_idx] = filtfilt(b, a, signal_data[:, lead_idx])
            
            logging.info(f"Baseline wander removed using {self.highpass_cutoff}Hz high-pass filter")
            
            return filtered_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def reduce_noise_wavelet(
        self,
        signal_data: np.ndarray
    ) -> np.ndarray:
        """
        Reduce noise using wavelet denoising
        
        Wavelet denoising is effective for:
        - High-frequency noise (muscle artifacts, powerline interference)
        - Preserving ECG morphology (QRS complex, P-wave, T-wave)
        
        Uses soft thresholding with universal threshold
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            
        Returns:
            Denoised signal
        """
        try:
            denoised_signal = np.zeros_like(signal_data)
            
            for lead_idx in range(signal_data.shape[1]):
                lead_signal = signal_data[:, lead_idx]
                
                # Wavelet decomposition
                coeffs = pywt.wavedec(lead_signal, self.wavelet, level=self.wavelet_level)
                
                # Calculate universal threshold
                sigma = np.median(np.abs(coeffs[-1])) / 0.6745
                threshold = sigma * np.sqrt(2 * np.log(len(lead_signal)))
                
                # Apply soft thresholding to detail coefficients
                coeffs_thresholded = [coeffs[0]]  # Keep approximation coefficients
                for detail_coeff in coeffs[1:]:
                    coeffs_thresholded.append(pywt.threshold(detail_coeff, threshold, mode='soft'))
                
                # Reconstruct signal
                denoised_signal[:, lead_idx] = pywt.waverec(coeffs_thresholded, self.wavelet)[:len(lead_signal)]
            
            logging.info(f"Noise reduced using {self.wavelet} wavelet denoising (level={self.wavelet_level})")
            
            return denoised_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def apply_lowpass_filter(
        self,
        signal_data: np.ndarray,
        sampling_rate: int
    ) -> np.ndarray:
        """
        Apply low-pass filter to remove high-frequency noise
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Low-pass filtered signal
        """
        try:
            # Design low-pass Butterworth filter
            nyquist_freq = sampling_rate / 2.0
            normalized_cutoff = self.lowpass_cutoff / nyquist_freq
            
            # 4th order Butterworth filter
            b, a = butter(4, normalized_cutoff, btype='low', analog=False)
            
            # Apply filter to each lead
            filtered_signal = np.zeros_like(signal_data)
            for lead_idx in range(signal_data.shape[1]):
                filtered_signal[:, lead_idx] = filtfilt(b, a, signal_data[:, lead_idx])
            
            logging.info(f"Low-pass filter applied with cutoff={self.lowpass_cutoff}Hz")
            
            return filtered_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def normalize_signal(
        self,
        signal_data: np.ndarray,
        method: str = 'zscore'
    ) -> np.ndarray:
        """
        Normalize ECG signal
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            method: Normalization method ('zscore', 'minmax', 'robust')
            
        Returns:
            Normalized signal
        """
        try:
            normalized_signal = np.zeros_like(signal_data)
            
            for lead_idx in range(signal_data.shape[1]):
                lead_signal = signal_data[:, lead_idx]
                
                if method == 'zscore':
                    # Z-score normalization (mean=0, std=1)
                    mean = np.mean(lead_signal)
                    std = np.std(lead_signal)
                    if std > 0:
                        normalized_signal[:, lead_idx] = (lead_signal - mean) / std
                    else:
                        normalized_signal[:, lead_idx] = lead_signal
                
                elif method == 'minmax':
                    # Min-max normalization to [0, 1]
                    min_val = np.min(lead_signal)
                    max_val = np.max(lead_signal)
                    if max_val > min_val:
                        normalized_signal[:, lead_idx] = (lead_signal - min_val) / (max_val - min_val)
                    else:
                        normalized_signal[:, lead_idx] = lead_signal
                
                elif method == 'robust':
                    # Robust normalization using median and IQR
                    median = np.median(lead_signal)
                    q75, q25 = np.percentile(lead_signal, [75, 25])
                    iqr = q75 - q25
                    if iqr > 0:
                        normalized_signal[:, lead_idx] = (lead_signal - median) / iqr
                    else:
                        normalized_signal[:, lead_idx] = lead_signal
                
                else:
                    raise ValueError(f"Unknown normalization method: {method}")
            
            logging.info(f"Signal normalized using {method} method")
            
            return normalized_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def resample_signal(
        self,
        signal_data: np.ndarray,
        original_sampling_rate: int
    ) -> np.ndarray:
        """
        Resample signal to target sampling rate
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            original_sampling_rate: Original sampling rate in Hz
            
        Returns:
            Resampled signal
        """
        try:
            if original_sampling_rate == self.target_sampling_rate:
                logging.info(f"No resampling needed (already at {self.target_sampling_rate}Hz)")
                return signal_data
            
            # Calculate number of samples after resampling
            num_samples_new = int(len(signal_data) * self.target_sampling_rate / original_sampling_rate)
            
            # Resample each lead
            resampled_signal = np.zeros((num_samples_new, signal_data.shape[1]))
            for lead_idx in range(signal_data.shape[1]):
                resampled_signal[:, lead_idx] = resample(signal_data[:, lead_idx], num_samples_new)
            
            logging.info(f"Signal resampled from {original_sampling_rate}Hz to {self.target_sampling_rate}Hz: "
                        f"{signal_data.shape[0]} -> {num_samples_new} samples")
            
            return resampled_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def segment_signal(
        self,
        signal_data: np.ndarray
    ) -> np.ndarray:
        """
        Segment or pad signal to target length
        
        Args:
            signal_data: ECG signal (num_samples, 12)
            
        Returns:
            Segmented/padded signal of shape (target_length, 12)
        """
        try:
            current_length = signal_data.shape[0]
            
            if current_length == self.target_length:
                return signal_data
            
            elif current_length > self.target_length:
                # Truncate from center
                start_idx = (current_length - self.target_length) // 2
                segmented_signal = signal_data[start_idx:start_idx + self.target_length, :]
                logging.info(f"Signal truncated from {current_length} to {self.target_length} samples")
            
            else:
                # Pad with zeros
                pad_length = self.target_length - current_length
                pad_before = pad_length // 2
                pad_after = pad_length - pad_before
                segmented_signal = np.pad(
                    signal_data,
                    ((pad_before, pad_after), (0, 0)),
                    mode='constant',
                    constant_values=0
                )
                logging.info(f"Signal padded from {current_length} to {self.target_length} samples")
            
            return segmented_signal
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def preprocess(
        self,
        record_path: str,
        sampling_rate: int = 100,
        apply_baseline_removal: bool = True,
        apply_wavelet_denoising: bool = True,
        apply_lowpass: bool = True,
        normalization_method: str = 'zscore'
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline
        
        Args:
            record_path: Path to ECG record (without extension)
            sampling_rate: Sampling rate to load (100 or 500 Hz)
            apply_baseline_removal: Whether to remove baseline wander
            apply_wavelet_denoising: Whether to apply wavelet denoising
            apply_lowpass: Whether to apply low-pass filter
            normalization_method: Normalization method ('zscore', 'minmax', 'robust')
            
        Returns:
            Preprocessed ECG signal of shape (target_length, 12)
        """
        try:
            logging.info(f"Starting ECG preprocessing for {record_path}")
            
            # Step 1: Load signal
            signal_data, actual_sampling_rate = self.load_ecg_signal(record_path, sampling_rate)
            
            # Step 2: Remove baseline wander
            if apply_baseline_removal:
                signal_data = self.remove_baseline_wander(signal_data, actual_sampling_rate)
            
            # Step 3: Apply low-pass filter
            if apply_lowpass:
                signal_data = self.apply_lowpass_filter(signal_data, actual_sampling_rate)
            
            # Step 4: Wavelet denoising
            if apply_wavelet_denoising:
                signal_data = self.reduce_noise_wavelet(signal_data)
            
            # Step 5: Resample to target sampling rate
            signal_data = self.resample_signal(signal_data, actual_sampling_rate)
            
            # Step 6: Normalize
            signal_data = self.normalize_signal(signal_data, method=normalization_method)
            
            # Step 7: Segment/pad to target length
            signal_data = self.segment_signal(signal_data)
            
            logging.info(f"ECG preprocessing completed: final shape={signal_data.shape}")
            
            return signal_data
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def preprocess_batch(
        self,
        record_paths: list,
        **kwargs
    ) -> np.ndarray:
        """
        Preprocess multiple ECG records in batch
        
        Args:
            record_paths: List of paths to ECG records
            **kwargs: Additional arguments for preprocess()
            
        Returns:
            Batch of preprocessed ECG signals of shape (batch_size, target_length, 12)
        """
        try:
            batch_signals = []
            
            for record_path in record_paths:
                signal_data = self.preprocess(record_path, **kwargs)
                batch_signals.append(signal_data)
            
            batch_signals = np.array(batch_signals)
            
            logging.info(f"Batch preprocessing completed: {len(record_paths)} records, "
                        f"shape={batch_signals.shape}")
            
            return batch_signals
            
        except Exception as e:
            raise CustomException(e, sys)


def extract_ecg_features(signal_data: np.ndarray) -> Dict[str, float]:
    """
    Extract basic ECG features for clinical interpretation
    
    Args:
        signal_data: Preprocessed ECG signal (target_length, 12)
        
    Returns:
        Dictionary of extracted features
    """
    try:
        features = {}
        
        # Calculate heart rate from Lead II (index 1)
        lead_ii = signal_data[:, 1]
        
        # Find R-peaks using simple peak detection
        peaks, _ = signal.find_peaks(lead_ii, distance=50, prominence=0.5)
        
        if len(peaks) > 1:
            # Calculate RR intervals
            rr_intervals = np.diff(peaks)
            mean_rr = np.mean(rr_intervals)
            
            # Heart rate (assuming 100Hz sampling rate, 1000 samples = 10 seconds)
            features['heart_rate'] = 60.0 / (mean_rr / 100.0) if mean_rr > 0 else 0
            
            # Heart rate variability (SDNN)
            features['hrv_sdnn'] = np.std(rr_intervals)
            
            # Heart rate variability (RMSSD)
            features['hrv_rmssd'] = np.sqrt(np.mean(np.square(np.diff(rr_intervals))))
        else:
            features['heart_rate'] = 0
            features['hrv_sdnn'] = 0
            features['hrv_rmssd'] = 0
        
        # Signal quality metrics
        features['signal_quality'] = np.mean(np.abs(signal_data))
        features['signal_std'] = np.std(signal_data)
        
        logging.info(f"Extracted ECG features: HR={features['heart_rate']:.1f} bpm")
        
        return features
        
    except Exception as e:
        raise CustomException(e, sys)


if __name__ == "__main__":
    # Example usage
    preprocessor = ECGPreprocessor(
        target_sampling_rate=100,
        target_length=1000
    )
    
    # Example: preprocess a single ECG record
    record_path = "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records100/00000/00001_lr"
    
    try:
        preprocessed_signal = preprocessor.preprocess(record_path)
        print(f"Preprocessed signal shape: {preprocessed_signal.shape}")
        
        # Extract features
        features = extract_ecg_features(preprocessed_signal)
        print(f"Extracted features: {features}")
        
    except Exception as e:
        print(f"Error: {e}")
