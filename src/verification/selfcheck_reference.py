"""Verify the reference extractor on a generated RGB image without study data."""
import numpy as np
from reference_features import blocks, transform


def main():
    y,x=np.indices((64,96))
    rgb=np.stack(((3*x+5*y)%255,(x*x+11*y)%255,(y*y+7*x)%255),axis=-1).astype(np.uint8)
    planes=transform(rgb)
    for level,(real,imag) in enumerate(planes,1):
        size=(3,6,64//2**level,96//2**level)
        if real.shape!=size or imag.shape!=size:
            raise AssertionError(f"Incorrect orientation or spatial dimensions at scale {level}")
    expected={"E7":-5.5,"E8":-5.8515625,"P":-5.14453125,"L4":-0.5882059733072915,
              "C04":0.008215218782424927,"C21":-0.131103515625}
    tables=[blocks(rgb,continuous=c) for c in (False,True)]
    for table in tables:
        for key,value in expected.items():
            np.testing.assert_allclose(table[key].ravel()[0],value,rtol=0,atol=1.e-12)
    for key in tables[0]:
        if key.startswith("C"):
            np.testing.assert_array_equal(tables[0][key][:-1],tables[1][key][:-1])
        else:
            np.testing.assert_array_equal(tables[0][key],tables[1][key])
    if not any(tables[0][key][-1]!=tables[1][key][-1] for key in tables[0] if key.startswith("C")):
        raise AssertionError("Interpolated and tabulated shape agree at every coordinate")
    print("Three wavelet scales and both shape estimators passed the generated-image check.")


if __name__=="__main__":
    main()
