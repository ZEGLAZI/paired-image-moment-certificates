"""Compare replayed quantitative results with the evidence release at their print precision."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_and_compare(stored,fresh,name,keys,numeric,labels):
    ref=pd.read_csv(stored/name).set_index(keys).sort_index()
    test=pd.read_csv(fresh/name).set_index(keys).sort_index()
    if not ref.index.is_unique or not ref.index.equals(test.index):
        raise ValueError(f"{name}: row identity mismatch")
    for item in labels:
        if not ref[item].equals(test[item]):
            raise ValueError(f"{name}: {item} differs")
    for item in numeric:
        if not np.allclose(test[item],ref[item],atol=2e-10,rtol=1e-8,equal_nan=True):
            raise ValueError(f"{name}: difference in {item}")
    print(name,len(ref),"rows matched")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reproduced',type=Path,nargs='?',default=Path('reproduced'))
    args=parser.parse_args()
    pair=(Path(__file__).resolve().parent/'results',args.reproduced)
    load_and_compare(*pair,'image_margins.csv',['collection','estimator','pair','side','rival'],
                     ['separation_h_upper','separation_x_upper','observed_margin_lower','ball_margin_lower'],
                     ['winner','target','common','branch_certified','native_exact'])
    for scene in ('Igneous','Drexel','Meta','COIL'):
        load_and_compare(*pair,f'native_grid_{scene}.csv',['group','grid_index'],[],
                         ['cells','lower_code','cells_at_upper_code','pooled_hex','standardized_hex'])
        load_and_compare(*pair,f'minimum_{scene}.csv',['scene','query'],['positive_lower','observed_lower','adverse_lower'],
                         ['winner','minimum','mask','cheaper_masks','witnesses'])
    for scene in ('Drexel','KTH'):
        load_and_compare(*pair,f'camera_{scene}.csv',['collection','query','method'],['positive_lower','observed_lower'],
                         ['winner','mask','cost'])
    load_and_compare(*pair,'timing_contrasts.csv',['base','method'],['saved_ms','lower_ms','upper_ms'],[])
    load_and_compare(*pair,'timing_images.csv',['base','method','material','image'],['paired_median_ms'],[])
    load_and_compare(*pair,'precision_by_pair.csv',['panel','specimen','encoding'],
                     ['separation_h_lower','separation_h_upper','separation_colour_lower','separation_colour_upper','worst_ball_margin_lower'],
                     ['target','winner_a','winner_b','same_labels_as_original','switch','common','certified','common_h_pass','common_colour_pass'])
