import unittest
import numpy as np
from segmentation import stitch_strips,selected_mask,color_mask,decode_ground_truth,png_bytes,metrics,CVAT_PALETTE,overlay_preview

class Tests(unittest.TestCase):
    def test_stitch(self):
        for h,w in [(11,7),(4032,2268),(2268,4032)]:
            mask=np.arange(h,dtype=np.uint16)[:,None]%4
            mask=np.broadcast_to(mask,(h,w)).astype(np.uint8)
            x=np.stack([mask]*3,axis=-1)
            for o in (0,64,128):
                pred=stitch_strips(x,lambda strip:strip[:,:,0],o)
                self.assertTrue(np.array_equal(pred,mask))
    def test_classes(self):
        m=np.array([[0,1,2,3]],np.uint8)
        for i in (1,2,3):
            self.assertEqual(np.count_nonzero(selected_mask(m,i)),1)
            self.assertEqual(np.count_nonzero(color_mask(m,i).any(2)),1)
        self.assertTrue(np.array_equal(decode_ground_truth(png_bytes(m),m.shape),m))
        self.assertTrue(np.array_equal(decode_ground_truth(png_bytes(CVAT_PALETTE[m]),m.shape),m))
        self.assertTrue(np.all(metrics(m,m)['Dice']==1))
    def test_overlay(self):
        m=np.array([[0,1],[2,3]],np.uint8)
        x=np.full((2,2,3),100,np.uint8)
        p=overlay_preview(x,m,2)
        self.assertTrue(np.array_equal(p[0],x[0]))
        self.assertTrue(np.array_equal(p[1,1],x[1,1]))
        self.assertFalse(np.array_equal(p[1,0],x[1,0]))
if __name__=="__main__": unittest.main()
