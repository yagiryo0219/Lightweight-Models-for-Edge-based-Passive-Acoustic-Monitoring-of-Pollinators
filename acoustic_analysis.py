# acoustic_analysis.py

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend for environments without display
import matplotlib.pyplot as plt
import sys
import librosa

# Add path
sys.path.append('/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper')
import gnezdilnice_utils

# Center frequency (Hz) of each of the 128 mel bins used to build the loaded datasets (fmin=50, fmax=1450)
MEL_FREQS = librosa.mel_frequencies(n_mels=128 + 2, fmin=50, fmax=1450)[1:-1]

def load_datasets():
    """Load 4 datasets and check basic information"""
    
    datasets = {
        'ULaval': 'bande_spectrograms_50-1450_128_corrected-labels_selection.dat',
        'JSI': 'gnezdilnice_spectrograms_50-1450_128.dat',
        'Ohio': 'ohio_soybee_spectrograms_50-1450_128_bee_hard-labels_delete01sec.dat',
        'Patagonia': 'patagonian_spectrograms_50-1450_128.dat',
    }
    
    DATA_DIR = '/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper/journal'
    
    loaded_datasets = {}
    
    print("Loading datasets...")
    for name, filename in datasets.items():
        filepath = os.path.join(DATA_DIR, filename)
        try:
            data = gnezdilnice_utils.file2dict(filepath)
            loaded_datasets[name] = data
            print(f"✓ {name}: {len(data['data'])} samples")
            
            # Check label distribution
            labels = np.bincount(data['label'])
            if len(labels) >= 2:
                buzz_ratio = labels[1]/(labels[0]+labels[1])*100
                print(f"  No-buzz: {labels[0]}, Buzz: {labels[1]} ({buzz_ratio:.1f}%)")
            else:
                print(f"  Labels: {labels}")
                
        except Exception as e:
            print(f"✗ Failed to load {name}: {e}")
    
    print(f"\nSuccessfully loaded {len(loaded_datasets)} datasets")
    return loaded_datasets

def process_dataset(data, name):
    """Process single dataset"""
    
    # Convert to numpy array
    data_array = np.array(data['data'])  # (N, 128, 128)
    labels = np.array(data['label'])
    
    avg_all = np.mean(data_array, axis=0)  # (128, 128)
    
    buzz_mask = labels == 1
    nobuzz_mask = labels == 0
    
    if np.sum(buzz_mask) > 0:
        avg_buzz = np.mean(data_array[buzz_mask], axis=0)
    else:
        avg_buzz = np.zeros((128, 128))
        print(f"Warning: No buzz samples in {name}")
    
    if np.sum(nobuzz_mask) > 0:
        avg_nobuzz = np.mean(data_array[nobuzz_mask], axis=0)
    else:
        avg_nobuzz = np.zeros((128, 128))
        print(f"Warning: No no-buzz samples in {name}")
    
    # Buzz vs No-buzz difference
    within_diff = avg_buzz - avg_nobuzz
    
    # Frequency profile (average over time)
    buzz_freq_profile = np.mean(avg_buzz, axis=1)  # Buzz absolute value
    diff_freq_profile = np.mean(within_diff, axis=1)  # Buzz - No-buzz difference
    
    return {
        'avg_all': avg_all,
        'avg_buzz': avg_buzz,
        'avg_nobuzz': avg_nobuzz,
        'within_diff': within_diff,
        'buzz_freq_profile': buzz_freq_profile,
        'diff_freq_profile': diff_freq_profile
    }

def create_main_visualization(datasets_results):
    """Main visualization (5 rows x 5 columns)"""
    
    print("Creating main visualization...")
    
    dataset_names = list(datasets_results.keys())
    n_datasets = len(dataset_names)
    
    # 5x5 subplots
    fig, axes = plt.subplots(5, n_datasets, figsize=(5*n_datasets, 20))
    
    # Calculate range for unified color scale
    all_avg_all = [results['avg_all'] for results in datasets_results.values()]
    all_avg_buzz = [results['avg_buzz'] for results in datasets_results.values()]
    all_avg_nobuzz = [results['avg_nobuzz'] for results in datasets_results.values()]
    all_within_diff = [results['within_diff'] for results in datasets_results.values()]
    
    # Unified color scale
    global_min = min([np.min(arr) for arr in all_avg_all])
    global_max = max([np.max(arr) for arr in all_avg_all])
    
    buzz_nobuzz_min = min([np.min(arr) for arr in all_avg_buzz + all_avg_nobuzz])
    buzz_nobuzz_max = max([np.max(arr) for arr in all_avg_buzz + all_avg_nobuzz])
    
    within_diff_vmax = max([np.max(np.abs(arr)) for arr in all_within_diff])
    
    # Process each dataset
    for col, dataset_name in enumerate(dataset_names):
        results = datasets_results[dataset_name]
        
        # Row 1: All data
        im1 = axes[0, col].imshow(results['avg_all'], cmap='viridis', aspect='auto', origin='lower',
                                 vmin=global_min, vmax=global_max)
        axes[0, col].set_title(f'{dataset_name.capitalize()} - All')
        if col == 0:
            axes[0, col].set_ylabel('Frequency (mel bins)')
        plt.colorbar(im1, ax=axes[0, col])
        
        # Row 2: Buzz data
        im2 = axes[1, col].imshow(results['avg_buzz'], cmap='viridis', aspect='auto', origin='lower',
                                 vmin=buzz_nobuzz_min, vmax=buzz_nobuzz_max)
        axes[1, col].set_title(f'{dataset_name.capitalize()} - Buzz')
        if col == 0:
            axes[1, col].set_ylabel('Frequency (mel bins)')
        plt.colorbar(im2, ax=axes[1, col])
        
        # Row 3: No-buzz data
        im3 = axes[2, col].imshow(results['avg_nobuzz'], cmap='viridis', aspect='auto', origin='lower',
                                 vmin=buzz_nobuzz_min, vmax=buzz_nobuzz_max)
        axes[2, col].set_title(f'{dataset_name.capitalize()} - No-buzz')
        if col == 0:
            axes[2, col].set_ylabel('Frequency (mel bins)')
        plt.colorbar(im3, ax=axes[2, col])
        
        # Row 4: Buzz vs No-buzz difference
        im4 = axes[3, col].imshow(results['within_diff'], cmap='RdBu_r', aspect='auto', origin='lower',
                                 vmin=-within_diff_vmax, vmax=within_diff_vmax)
        axes[3, col].set_title(f'{dataset_name.capitalize()} - Buzz vs No-buzz')
        if col == 0:
            axes[3, col].set_ylabel('Frequency (mel bins)')
        plt.colorbar(im4, ax=axes[3, col])
        
        # Row 5: Buzz frequency profile
        axes[4, col].plot(results['buzz_freq_profile'], range(128), color='blue', linewidth=2)
        axes[4, col].set_xlabel('Buzz Intensity')
        axes[4, col].set_title(f'{dataset_name.capitalize()} - Buzz Profile')
        axes[4, col].grid(True)
        if col == 0:
            axes[4, col].set_ylabel('Frequency (mel bins)')
    
    # Add Time (frames) label to bottom row
    for col in range(n_datasets):
        for row in range(4):  # All except bottom row
            axes[row, col].set_xlabel('Time (frames)')
    
    plt.tight_layout()
    
    # Save
    output_path = '/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper/acoustic_analysis/acoustic_environment_analysis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Main visualization saved to: {output_path}")
    plt.close()

def create_buzz_frequency_comparison(datasets_results):
    """Buzz frequency profile comparison (absolute values)"""
    
    print("Creating buzz frequency profiles comparison...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, (dataset_name, results) in enumerate(datasets_results.items()):
        color = colors[i % len(colors)]
        ax.plot(results['buzz_freq_profile'], MEL_FREQS,
               label=dataset_name.capitalize(), color=color, linewidth=2)

    ax.set_xlabel('Mean standardized log-mel intensity (buzz)', fontsize=16)
    ax.set_ylabel('Frequency (Hz)', fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True)
    ax.legend(fontsize=14)
    ax.text(0.02, 0.98, '(b)', transform=ax.transAxes,
             fontsize=18, fontweight='bold', va='top', ha='left')

    plt.tight_layout()
    
    # Save
    output_path = '/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper/acoustic_analysis/buzz_frequency_profiles_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Buzz frequency profiles comparison saved to: {output_path}")
    plt.close()

def create_diff_frequency_comparison(datasets_results):
    """Buzz difference frequency profile comparison (difference values)"""
    
    print("Creating buzz difference frequency profiles comparison...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, (dataset_name, results) in enumerate(datasets_results.items()):
        color = colors[i % len(colors)]
        ax.plot(results['diff_freq_profile'], MEL_FREQS,
               label=dataset_name.capitalize(), color=color, linewidth=2)

    ax.set_xlabel('Difference in standardized log-mel intensity (buzz − no-buzz)', fontsize=16)
    ax.set_ylabel('Frequency (Hz)', fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax.legend(fontsize=14)
    ax.text(0.02, 0.98, '(a)', transform=ax.transAxes,
             fontsize=18, fontweight='bold', va='top', ha='left')

    plt.tight_layout()
    
    # Save
    output_path = '/home/yagiryo/jsi/Acoustic-Monitoring-of-Solitary-Bee-Activity-at-Nesting-Boxes-Paper/acoustic_analysis/buzz_diff_frequency_profiles_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Buzz difference frequency profiles comparison saved to: {output_path}")
    plt.close()

def print_summary(datasets_results):
    """Output numerical summary"""
    
    print("\n=== Dataset Summary ===")
    for dataset_name, results in datasets_results.items():
        print(f"\n{dataset_name.upper()}:")
        print(f"  Within-dataset diff max: {np.max(np.abs(results['within_diff'])):.3f}")
        print(f"  Within-dataset diff mean: {np.mean(np.abs(results['within_diff'])):.3f}")
        
        # Frequency band with largest difference
        max_freq_idx = np.argmax(np.abs(results['diff_freq_profile']))
        print(f"  Max diff frequency bin: {max_freq_idx} (value: {results['diff_freq_profile'][max_freq_idx]:.3f})")

def main():
    """Execute main analysis"""
    print("Starting acoustic environment analysis for 5 datasets...")
    
    # Step 1: Load data
    datasets = load_datasets()
    
    if len(datasets) == 0:
        print("No datasets loaded. Exiting.")
        return
    
    # Step 2: Process each dataset
    datasets_results = {}
    for name, data in datasets.items():
        print(f"Processing {name}...")
        datasets_results[name] = process_dataset(data, name)
    
    # Step 3: Main visualization (5x5)
    create_main_visualization(datasets_results)
    
    # Step 4: Buzz frequency profile comparison (absolute values)
    create_buzz_frequency_comparison(datasets_results)
    
    # Step 5: Buzz difference frequency profile comparison (difference values)
    create_diff_frequency_comparison(datasets_results)
    
    # Step 6: Numerical summary
    print_summary(datasets_results)
    
    print("\nAnalysis completed successfully!")

if __name__ == "__main__":
    main()
