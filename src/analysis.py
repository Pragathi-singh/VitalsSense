"""Advanced data analysis utilities"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
import json


class DataAnalyzer:
    """Analyze processed dataset"""
    
    @staticmethod
    def analyze_dataset(processed_path: str) -> Dict:
        """Analyze processed dataset"""
        processed_path = Path(processed_path)
        
        analysis = {
            'subjects': [],
            'total_samples': 0,
            'total_frames': 0,
            'bpm_stats': {
                'mean': [],
                'std': [],
                'min': [],
                'max': []
            },
            'quality_stats': {
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0
            }
        }
        
        all_bpms = []
        all_qualities = []
        
        for subject_dir in sorted(processed_path.iterdir()):
            if not subject_dir.is_dir():
                continue
            
            subject_name = subject_dir.name
            samples = list(subject_dir.glob('sample_*.npz'))
            
            if not samples:
                continue
            
            subject_bpms = []
            subject_qualities = []
            
            for sample_file in samples:
                try:
                    data = np.load(sample_file)
                    bpm = float(data['ground_truth_bpm'])
                    quality = float(data['quality'])
                    
                    if bpm > 0:
                        subject_bpms.append(bpm)
                        all_bpms.append(bpm)
                        all_qualities.append(quality)
                        subject_qualities.append(quality)
                except:
                    pass
            
            if subject_bpms:
                analysis['subjects'].append({
                    'name': subject_name,
                    'num_samples': len(samples),
                    'mean_bpm': float(np.mean(subject_bpms)),
                    'mean_quality': float(np.mean(subject_qualities))
                })
                
                analysis['total_samples'] += len(samples)
                analysis['bpm_stats']['mean'].append(float(np.mean(subject_bpms)))
                analysis['bpm_stats']['std'].append(float(np.std(subject_bpms)))
                analysis['bpm_stats']['min'].append(float(np.min(subject_bpms)))
                analysis['bpm_stats']['max'].append(float(np.max(subject_bpms)))
        
        if all_bpms:
            analysis['quality_stats'] = {
                'mean': float(np.mean(all_qualities)),
                'std': float(np.std(all_qualities)),
                'min': float(np.min(all_qualities)),
                'max': float(np.max(all_qualities))
            }
            
            analysis['bpm_overall'] = {
                'mean': float(np.mean(all_bpms)),
                'std': float(np.std(all_bpms)),
                'min': float(np.min(all_bpms)),
                'max': float(np.max(all_bpms))
            }
        
        return analysis
    
    @staticmethod
    def save_analysis(analysis: Dict, output_path: str = 'outputs/data_analysis.json'):
        """Save analysis to file"""
        with open(output_path, 'w') as f:
            json.dump(analysis, f, indent=2)
    
    @staticmethod
    def print_analysis(analysis: Dict):
        """Print analysis summary"""
        print("\n" + "="*80)
        print("DATASET ANALYSIS")
        print("="*80)
        
        print(f"\nTotal Subjects: {len(analysis['subjects'])}")
        print(f"Total Samples: {analysis['total_samples']}")
        
        if 'bpm_overall' in analysis:
            bpm_stats = analysis['bpm_overall']
            print(f"\nBPM Statistics (Overall):")
            print(f"  Mean: {bpm_stats['mean']:.1f}")
            print(f"  Std:  {bpm_stats['std']:.1f}")
            print(f"  Range: {bpm_stats['min']:.0f}-{bpm_stats['max']:.0f}")
        
        quality_stats = analysis['quality_stats']
        print(f"\nSignal Quality (Overall):")
        print(f"  Mean: {quality_stats['mean']:.3f}")
        print(f"  Std:  {quality_stats['std']:.3f}")
        
        print(f"\nSubjects:")
        for subj in analysis['subjects'][:10]:  # First 10
            print(f"  {subj['name']}: {subj['num_samples']} samples, "
                  f"BPM={subj['mean_bpm']:.1f}, Quality={subj['mean_quality']:.3f}")
        
        if len(analysis['subjects']) > 10:
            print(f"  ... and {len(analysis['subjects']) - 10} more")
        
        print("="*80)


if __name__ == '__main__':
    import sys
    
    processed_path = sys.argv[1] if len(sys.argv) > 1 else 'processed'
    
    analyzer = DataAnalyzer()
    analysis = analyzer.analyze_dataset(processed_path)
    analyzer.save_analysis(analysis)
    analyzer.print_analysis(analysis)
