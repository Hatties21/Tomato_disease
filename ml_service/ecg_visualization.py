"""
ECG Visualization Module

Generates ECG plots with abnormality highlighting for medical interpretation.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Vietnamese lead names
LEAD_NAMES_VI = {
    0: 'Chuyển đạo I',
    1: 'Chuyển đạo II',
    2: 'Chuyển đạo III',
    3: 'aVR',
    4: 'aVL',
    5: 'aVF',
    6: 'V1',
    7: 'V2',
    8: 'V3',
    9: 'V4',
    10: 'V5',
    11: 'V6'
}


def generate_ecg_plot_with_highlights(ecg_signal, ecg_features, output_dir='backend/uploads/ecg_plots'):
    """
    Generate ECG plot with abnormality highlights
    
    Args:
        ecg_signal: numpy array of shape (12, N)
        ecg_features: dict of extracted features
        output_dir: directory to save plots
        
    Returns:
        dict: Paths to generated plot images
    """
    try:
        # Convert to absolute path
        if not os.path.isabs(output_dir):
            # Get project root (2 levels up from ml_service/)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            output_dir = os.path.join(project_root, output_dir)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Generate timestamp for unique filename
        import time
        timestamp = int(time.time() * 1000)
        
        # Generate main 12-lead plot
        main_plot_path = generate_12_lead_plot(
            ecg_signal, 
            ecg_features,
            output_path / f'ecg_12lead_{timestamp}.png'
        )
        
        # Generate Lead II detail plot (most important for rhythm analysis)
        lead_ii_plot_path = generate_lead_detail_plot(
            ecg_signal[1, :],  # Lead II
            ecg_features,
            'Chuyển đạo II',
            output_path / f'ecg_lead_ii_{timestamp}.png'
        )
        
        result = {
            'main_plot': f'/uploads/ecg_plots/ecg_12lead_{timestamp}.png'.replace('\\', '/'),
            'lead_ii_plot': f'/uploads/ecg_plots/ecg_lead_ii_{timestamp}.png'.replace('\\', '/'),
            'timestamp': timestamp
        }
        
        logger.info(f"✓ Generated ECG plots: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Error generating ECG plots: {str(e)}")
        return None


def generate_12_lead_plot(ecg_signal, ecg_features, output_path):
    """Generate standard 12-lead ECG plot"""
    try:
        fig, axes = plt.subplots(6, 2, figsize=(16, 12))
        fig.suptitle('Điện Tâm Đồ 12 Chuyển Đạo', fontsize=16, fontweight='bold')
        
        sampling_rate = 100  # Hz
        duration = ecg_signal.shape[1] / sampling_rate
        time_axis = np.linspace(0, duration, ecg_signal.shape[1])
        
        # Plot each lead
        for i in range(12):
            row = i // 2
            col = i % 2
            ax = axes[row, col]
            
            # Plot ECG signal
            ax.plot(time_axis, ecg_signal[i, :], 'b-', linewidth=0.8)
            ax.set_title(LEAD_NAMES_VI[i], fontweight='bold')
            ax.set_xlabel('Thời gian (s)')
            ax.set_ylabel('Biên độ (mV)')
            ax.grid(True, alpha=0.3)
            
            # Highlight abnormal regions (simplified)
            highlight_abnormal_regions(ax, time_axis, ecg_signal[i, :], ecg_features)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Saved 12-lead plot: {output_path}")
        return str(output_path)
        
    except Exception as e:
        logger.error(f"Error generating 12-lead plot: {str(e)}")
        return None


def generate_lead_detail_plot(lead_signal, ecg_features, lead_name, output_path):
    """Generate detailed plot for a single lead with annotations"""
    try:
        fig, ax = plt.subplots(figsize=(16, 6))
        
        sampling_rate = 100  # Hz
        duration = len(lead_signal) / sampling_rate
        time_axis = np.linspace(0, duration, len(lead_signal))
        
        # Plot ECG signal
        ax.plot(time_axis, lead_signal, 'b-', linewidth=1.2, label='Tín hiệu ECG')
        
        # Highlight abnormal regions with color coding
        highlight_abnormal_regions_detailed(ax, time_axis, lead_signal, ecg_features)
        
        # Add feature annotations
        add_feature_annotations(ax, ecg_features)
        
        # Styling
        ax.set_title(f'{lead_name} - Chi Tiết Với Vùng Bất Thường', fontsize=14, fontweight='bold')
        ax.set_xlabel('Thời gian (giây)', fontsize=12)
        ax.set_ylabel('Biên độ (mV)', fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right')
        
        # Add info box
        add_info_box(ax, ecg_features)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Saved detail plot: {output_path}")
        return str(output_path)
        
    except Exception as e:
        logger.error(f"Error generating detail plot: {str(e)}")
        return None


def highlight_abnormal_regions(ax, time_axis, signal, ecg_features):
    """Highlight abnormal regions on ECG plot"""
    try:
        # Find R peaks
        from scipy import signal as scipy_signal
        normalized = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        peaks, _ = scipy_signal.find_peaks(normalized, distance=40, height=0.5)
        
        # Check for abnormalities
        hr = ecg_features.get('heart_rate', {}).get('value', 75)
        hr_normal_range = ecg_features.get('heart_rate', {}).get('normal_range', (60, 100))
        
        # Highlight if heart rate is abnormal
        if hr < hr_normal_range[0] or hr > hr_normal_range[1]:
            # Highlight entire signal with light red background
            ax.axhspan(ax.get_ylim()[0], ax.get_ylim()[1], alpha=0.1, color='red')
        
        # Highlight irregular R-R intervals
        if len(peaks) > 1:
            rr_intervals = np.diff(peaks)
            rr_std = np.std(rr_intervals)
            rr_mean = np.mean(rr_intervals)
            
            for i in range(len(peaks) - 1):
                # If R-R interval is too different from mean
                if abs(rr_intervals[i] - rr_mean) > 2 * rr_std:
                    # Highlight this region
                    start_time = time_axis[peaks[i]]
                    end_time = time_axis[peaks[i + 1]]
                    ax.axvspan(start_time, end_time, alpha=0.2, color='orange')
        
    except Exception as e:
        logger.warning(f"Could not highlight abnormal regions: {str(e)}")


def highlight_abnormal_regions_detailed(ax, time_axis, signal, ecg_features):
    """Highlight abnormal regions with detailed color coding"""
    try:
        from scipy import signal as scipy_signal
        
        # Find R peaks
        normalized = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        peaks, _ = scipy_signal.find_peaks(normalized, distance=40, height=0.5)
        
        # Get features
        hr = ecg_features.get('heart_rate', {}).get('value', 75)
        hr_range = ecg_features.get('heart_rate', {}).get('normal_range', (60, 100))
        rhythm_regularity = ecg_features.get('rhythm_regularity', {}).get('value', 100)
        st_deviation = ecg_features.get('st_deviation', {}).get('value', 0)
        
        # Color coding for abnormalities
        colors = {
            'critical': '#ff4444',  # Red
            'warning': '#ffaa00',   # Orange
            'normal': '#44ff44'     # Green
        }
        
        # 1. Highlight based on heart rate
        if hr < hr_range[0]:
            # Bradycardia (slow heart rate)
            ax.axhspan(ax.get_ylim()[0], ax.get_ylim()[1], alpha=0.08, color=colors['warning'], 
                      label='Nhịp tim chậm')
        elif hr > hr_range[1]:
            # Tachycardia (fast heart rate)
            ax.axhspan(ax.get_ylim()[0], ax.get_ylim()[1], alpha=0.08, color=colors['critical'], 
                      label='Nhịp tim nhanh')
        
        # 2. Highlight irregular R-R intervals
        if len(peaks) > 1 and rhythm_regularity < 80:
            rr_intervals = np.diff(peaks)
            rr_std = np.std(rr_intervals)
            rr_mean = np.mean(rr_intervals)
            
            for i in range(len(peaks) - 1):
                if abs(rr_intervals[i] - rr_mean) > 1.5 * rr_std:
                    start_time = time_axis[peaks[i]]
                    end_time = time_axis[peaks[i + 1]]
                    ax.axvspan(start_time, end_time, alpha=0.15, color=colors['warning'])
        
        # 3. Highlight ST segment deviation
        if abs(st_deviation) > 0.05:
            # Mark ST segments
            for peak_idx in peaks:
                st_start = peak_idx + int(0.08 * 100)  # 80ms after R peak
                st_end = peak_idx + int(0.12 * 100)    # 120ms after R peak
                
                if st_end < len(time_axis):
                    ax.axvspan(time_axis[st_start], time_axis[st_end], 
                             alpha=0.2, color=colors['critical'])
        
        # 4. Mark R peaks
        if len(peaks) > 0:
            ax.plot(time_axis[peaks], signal[peaks], 'ro', markersize=6, 
                   label='Đỉnh R', zorder=5)
        
    except Exception as e:
        logger.warning(f"Could not highlight detailed regions: {str(e)}")


def add_feature_annotations(ax, ecg_features):
    """Add text annotations for key features"""
    try:
        # Get key features
        hr = ecg_features.get('heart_rate', {}).get('value', 0)
        qrs = ecg_features.get('qrs_duration', {}).get('value', 0)
        qt = ecg_features.get('qt_interval', {}).get('value', 0)
        
        # Add text box with key metrics
        textstr = f'Nhịp tim: {hr:.0f} bpm\n'
        textstr += f'QRS: {qrs:.0f} ms\n'
        textstr += f'QT: {qt:.0f} ms'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=props)
        
    except Exception as e:
        logger.warning(f"Could not add annotations: {str(e)}")


def add_info_box(ax, ecg_features):
    """Add information box with abnormality summary"""
    try:
        abnormalities = []
        
        # Check each feature
        for feature_name, feature_data in ecg_features.items():
            value = feature_data.get('value', 0)
            normal_range = feature_data.get('normal_range')
            
            if normal_range:
                min_val, max_val = normal_range
                if value < min_val or value > max_val:
                    status = 'Thấp' if value < min_val else 'Cao'
                    abnormalities.append(f"• {feature_data['name']}: {status}")
        
        if abnormalities:
            info_text = "Dấu hiệu bất thường:\n" + "\n".join(abnormalities[:5])
            props = dict(boxstyle='round', facecolor='#ffcccc', alpha=0.9)
        else:
            info_text = "✓ Không phát hiện bất thường rõ ràng"
            props = dict(boxstyle='round', facecolor='#ccffcc', alpha=0.9)
        
        ax.text(0.98, 0.02, info_text, transform=ax.transAxes, fontsize=9,
               verticalalignment='bottom', horizontalalignment='right', bbox=props)
        
    except Exception as e:
        logger.warning(f"Could not add info box: {str(e)}")
