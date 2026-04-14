"""
ECG Feature Extraction Module

Extracts medical features from ECG signals for explainability.
Uses signal processing to extract:
- Heart rate (BPM)
- R-R intervals
- QRS duration
- QT interval
- P wave, T wave amplitudes
- Heart rate variability (HRV) metrics
"""

import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
import logging

logger = logging.getLogger(__name__)


class ECGFeatureExtractor:
    """Extract interpretable features from ECG signals"""
    
    def __init__(self, sampling_rate=100):
        """
        Args:
            sampling_rate: Sampling rate in Hz (default: 100 Hz)
        """
        self.sampling_rate = sampling_rate
    
    def extract_features(self, ecg_signal):
        """
        Extract all features from ECG signal
        
        Args:
            ecg_signal: numpy array of shape (12, N) - 12 leads, N samples
            
        Returns:
            dict: Dictionary of extracted features with Vietnamese descriptions
        """
        try:
            # Use Lead II (index 1) as primary lead for feature extraction
            lead_ii = ecg_signal[1, :]
            
            features = {}
            
            # 1. Heart Rate (BPM)
            hr = self._calculate_heart_rate(lead_ii)
            features['heart_rate'] = {
                'value': hr,
                'name': 'Nhịp tim',
                'unit': 'bpm',
                'normal_range': (60, 100),
                'description': 'Số nhịp tim mỗi phút'
            }
            
            # 2. R-R Interval Statistics
            rr_intervals = self._detect_rr_intervals(lead_ii)
            if len(rr_intervals) > 0:
                rr_mean = np.mean(rr_intervals)
                rr_std = np.std(rr_intervals)
                
                features['rr_mean'] = {
                    'value': rr_mean,
                    'name': 'Khoảng cách R-R trung bình',
                    'unit': 'ms',
                    'normal_range': (600, 1000),
                    'description': 'Khoảng thời gian giữa các nhịp tim'
                }
                
                features['rr_std'] = {
                    'value': rr_std,
                    'name': 'Độ biến thiên R-R',
                    'unit': 'ms',
                    'normal_range': (20, 100),
                    'description': 'Mức độ thay đổi giữa các nhịp tim'
                }
            
            # 3. QRS Duration (estimated)
            qrs_duration = self._estimate_qrs_duration(lead_ii)
            features['qrs_duration'] = {
                'value': qrs_duration,
                'name': 'Độ rộng sóng QRS',
                'unit': 'ms',
                'normal_range': (80, 120),
                'description': 'Thời gian tâm thất co bóp'
            }
            
            # 4. QT Interval (estimated)
            qt_interval = self._estimate_qt_interval(lead_ii, hr)
            features['qt_interval'] = {
                'value': qt_interval,
                'name': 'Khoảng QT',
                'unit': 'ms',
                'normal_range': (350, 450),
                'description': 'Thời gian tâm thất hoạt động điện'
            }
            
            # 5. P Wave Amplitude
            p_amplitude = self._estimate_p_amplitude(lead_ii)
            features['p_amplitude'] = {
                'value': p_amplitude,
                'name': 'Biên độ sóng P',
                'unit': 'mV',
                'normal_range': (0.05, 0.25),
                'description': 'Cường độ tín hiệu tâm nhĩ'
            }
            
            # 6. T Wave Amplitude
            t_amplitude = self._estimate_t_amplitude(lead_ii)
            features['t_amplitude'] = {
                'value': t_amplitude,
                'name': 'Biên độ sóng T',
                'unit': 'mV',
                'normal_range': (0.1, 0.5),
                'description': 'Cường độ tín hiệu tái cực tâm thất'
            }
            
            # 7. Heart Rate Variability (HRV) - SDNN
            if len(rr_intervals) > 1:
                sdnn = np.std(rr_intervals)
                features['hrv_sdnn'] = {
                    'value': sdnn,
                    'name': 'Biến thiên nhịp tim (SDNN)',
                    'unit': 'ms',
                    'normal_range': (30, 100),
                    'description': 'Độ lệch chuẩn khoảng R-R'
                }
            
            # 8. Signal Quality Metrics
            snr = self._calculate_snr(lead_ii)
            features['signal_quality'] = {
                'value': snr,
                'name': 'Chất lượng tín hiệu',
                'unit': 'dB',
                'normal_range': (10, 40),
                'description': 'Tỷ lệ tín hiệu/nhiễu'
            }
            
            # 9. ST Segment Deviation (estimated)
            st_deviation = self._estimate_st_deviation(lead_ii)
            features['st_deviation'] = {
                'value': st_deviation,
                'name': 'Độ lệch đoạn ST',
                'unit': 'mV',
                'normal_range': (-0.05, 0.05),
                'description': 'Mức độ lệch đoạn ST (dấu hiệu thiếu máu cơ tim)'
            }
            
            # 10. Rhythm Regularity
            rhythm_regularity = self._calculate_rhythm_regularity(rr_intervals)
            features['rhythm_regularity'] = {
                'value': rhythm_regularity,
                'name': 'Độ đều đặn nhịp tim',
                'unit': '%',
                'normal_range': (80, 100),
                'description': 'Mức độ đều đặn của nhịp tim'
            }
            
            logger.info(f"✓ Extracted {len(features)} ECG features")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting ECG features: {str(e)}")
            return {}
    
    def _calculate_heart_rate(self, signal_data):
        """Calculate heart rate in BPM"""
        # Find R peaks using simple peak detection
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) < 2:
            return 75.0  # Default
        
        # Calculate average R-R interval
        rr_intervals = np.diff(peaks) / self.sampling_rate  # in seconds
        avg_rr = np.mean(rr_intervals)
        
        # Convert to BPM
        hr = 60.0 / avg_rr if avg_rr > 0 else 75.0
        return round(hr, 1)
    
    def _find_r_peaks(self, signal_data):
        """Find R peaks in ECG signal"""
        # Normalize signal
        normalized = (signal_data - np.mean(signal_data)) / (np.std(signal_data) + 1e-8)
        
        # Find peaks with minimum distance
        min_distance = int(0.4 * self.sampling_rate)  # 0.4 seconds minimum
        peaks, _ = signal.find_peaks(normalized, distance=min_distance, height=0.5)
        
        return peaks
    
    def _detect_rr_intervals(self, signal_data):
        """Detect R-R intervals in milliseconds"""
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) < 2:
            return np.array([])
        
        # Calculate intervals in milliseconds
        rr_intervals = np.diff(peaks) / self.sampling_rate * 1000
        return rr_intervals
    
    def _estimate_qrs_duration(self, signal_data):
        """Estimate QRS complex duration"""
        # Simplified estimation: ~80-120 ms typical
        # Use signal width at half maximum
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) == 0:
            return 100.0  # Default
        
        # Estimate from first peak
        peak_idx = peaks[0]
        peak_value = signal_data[peak_idx]
        half_max = peak_value / 2
        
        # Find width at half maximum
        left_idx = peak_idx
        while left_idx > 0 and signal_data[left_idx] > half_max:
            left_idx -= 1
        
        right_idx = peak_idx
        while right_idx < len(signal_data) - 1 and signal_data[right_idx] > half_max:
            right_idx += 1
        
        width_samples = right_idx - left_idx
        width_ms = (width_samples / self.sampling_rate) * 1000
        
        return round(width_ms, 1)
    
    def _estimate_qt_interval(self, signal_data, heart_rate):
        """Estimate QT interval using Bazett's formula"""
        # QTc = QT / sqrt(RR)
        # Typical QT: 350-450 ms
        rr_interval = 60000 / heart_rate  # in ms
        qt_estimated = 0.4 * np.sqrt(rr_interval)  # Simplified
        
        return round(qt_estimated, 1)
    
    def _estimate_p_amplitude(self, signal_data):
        """Estimate P wave amplitude"""
        # Simplified: look for small peaks before R peaks
        # Typical: 0.05-0.25 mV
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) == 0:
            return 0.15  # Default
        
        # Look before first R peak
        search_window = int(0.2 * self.sampling_rate)  # 200ms before R
        if peaks[0] > search_window:
            p_region = signal_data[peaks[0] - search_window:peaks[0]]
            p_amp = np.max(np.abs(p_region))
            return round(p_amp, 3)
        
        return 0.15
    
    def _estimate_t_amplitude(self, signal_data):
        """Estimate T wave amplitude"""
        # Simplified: look for peaks after R peaks
        # Typical: 0.1-0.5 mV
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) == 0:
            return 0.3  # Default
        
        # Look after first R peak
        search_start = peaks[0] + int(0.1 * self.sampling_rate)  # 100ms after R
        search_end = peaks[0] + int(0.4 * self.sampling_rate)  # 400ms after R
        
        if search_end < len(signal_data):
            t_region = signal_data[search_start:search_end]
            t_amp = np.max(np.abs(t_region))
            return round(t_amp, 3)
        
        return 0.3
    
    def _calculate_snr(self, signal_data):
        """Calculate signal-to-noise ratio"""
        # Simplified SNR calculation
        signal_power = np.mean(signal_data ** 2)
        noise_estimate = np.var(np.diff(signal_data))  # High-frequency noise
        
        if noise_estimate > 0:
            snr = 10 * np.log10(signal_power / noise_estimate)
            return round(snr, 1)
        
        return 20.0  # Default
    
    def _estimate_st_deviation(self, signal_data):
        """Estimate ST segment deviation"""
        # Simplified: measure baseline deviation after QRS
        peaks = self._find_r_peaks(signal_data)
        
        if len(peaks) == 0:
            return 0.0
        
        # ST segment is ~80-120ms after R peak
        st_start = peaks[0] + int(0.08 * self.sampling_rate)
        st_end = peaks[0] + int(0.12 * self.sampling_rate)
        
        if st_end < len(signal_data):
            st_segment = signal_data[st_start:st_end]
            baseline = np.mean(signal_data[:int(0.1 * self.sampling_rate)])
            st_dev = np.mean(st_segment) - baseline
            return round(st_dev, 3)
        
        return 0.0
    
    def _calculate_rhythm_regularity(self, rr_intervals):
        """Calculate rhythm regularity as percentage"""
        if len(rr_intervals) < 2:
            return 100.0
        
        # Calculate coefficient of variation
        cv = (np.std(rr_intervals) / np.mean(rr_intervals)) * 100
        
        # Convert to regularity percentage (inverse of CV)
        regularity = max(0, 100 - cv)
        return round(regularity, 1)


def extract_ecg_features(ecg_signal, sampling_rate=100):
    """
    Convenience function to extract ECG features
    
    Args:
        ecg_signal: numpy array of shape (12, N)
        sampling_rate: sampling rate in Hz
        
    Returns:
        dict: Extracted features
    """
    extractor = ECGFeatureExtractor(sampling_rate=sampling_rate)
    return extractor.extract_features(ecg_signal)
