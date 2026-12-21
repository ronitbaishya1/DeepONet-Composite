"""Run with python test_replay.py. The ODB reader tests use simulated field objects."""
import csv, hashlib, json, sys, unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from replay import HOME, Mesh, load_inputs, scores, RULES, schedule
from abaqus import extract_cut as cut

class K11Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.cases=load_inputs()
        cls.m=Mesh(cls.data)

    def test_geometry_and_pair_safety(self):
        self.m.reference_checks()
        bad=self.m.base.copy()
        bad[self.m.support[0,0]]=not bad[self.m.support[0,0]]
        with self.assertRaisesRegex(ValueError,'Split cohesive'):
            self.m.geometry(bad)

    def test_no_future_inputs(self):
        for d in self.cases.values():
            args=[d[k] for k in ('current','point','graph')]
            risk=scores(self.m,*args)
            for n in (1,58,len(d['current'])-1):
                prefix=scores(self.m,*[x[:n] for x in args])
                for key in RULES:
                    np.testing.assert_array_equal(risk[key][:n],prefix[key])
            np.testing.assert_array_equal(risk['lag'][0],np.zeros(576))
            np.testing.assert_allclose(risk['lag'][1:],np.diff(d['current'][:,:,1].astype(float),axis=0))

    def test_weighted_operator(self):
        m=self.m
        np.testing.assert_allclose(m.smooth(np.ones(576)),1.)
        x=np.random.default_rng(2026).normal(size=576)
        kx=(x-m.smooth(x))*m.deg/.25
        i,j=m.ij
        self.assertAlmostEqual(kx.sum(),0.,places=9)
        self.assertAlmostEqual(np.dot(x,kx),np.sum(m.w*(x[i]-x[j])**2),places=8)

    def test_coverage_and_determinism(self):
        with np.load(HOME/'results'/'solid_masks.npz',allow_pickle=False) as z:
            for name,d in self.cases.items():
                r=scores(self.m,d['current'],d['point'],d['graph'])
                for method in RULES:
                    pred=schedule(self.m,'xy',r[method])
                    np.testing.assert_array_equal(pred.sum(1),1944)
                    np.testing.assert_array_equal(pred,np.unpackbits(z[name+'__xy__'+method],axis=1))
                    if method=='fixed':
                        co=self.m.geometry(pred[0])[0]
                        self.assertFalse((d['truth'][:,~co,1]>d['current'][:,~co,1]).any())
        with (HOME/'results'/'budget_sweep.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),126)
        for r in rows:
            self.assertEqual(int(r['fe_solids'])*2,int(r['coh_cells'])*9)
            self.assertTrue(0<=float(r['capture'])<=1.00000001)

    def test_force_reader_vector_and_split(self):
        conn=np.array([[1,2,3,4,7,8,9,10],[2,3,5,6,11,12,13,14]])
        lookup=cut.prepare_lookup(conn)
        rng=np.random.default_rng(44)
        xyz=rng.normal(size=(2,8,3))
        order=rng.permutation(conn.size)
        def field(component):
            vals=[]
            for k in order:
                data=xyz.reshape(-1,3)[k]
                vals.append(NS(nodeLabel=conn.ravel()[k],elementLabel=k//8+1,
                               precision='SINGLE_PRECISION',position='ELEMENT_NODAL',
                               data=data if component is None else data[component]))
            return NS(getSubset=lambda region:NS(values=vals))
        with patch.dict(sys.modules,{'abaqusConstants':NS(ELEMENT_NODAL='ELEMENT_NODAL')}):
            for fields in ({'NFORC':field(None)},{'NFORC'+str(i+1):field(i) for i in range(3)}):
                out=cut.read_forces(NS(fieldOutputs=fields),None,lookup)
                np.testing.assert_array_equal(out,xyz)
        with self.assertRaises(ValueError):
            cut.reorder([1,1],[2,2],lookup)
        nodes,a,b=cut.assemble(conn,np.array([True,False]),xyz)
        np.testing.assert_array_equal(nodes,[2,3])
        np.testing.assert_array_equal(a,xyz[0,1:3])
        np.testing.assert_array_equal(b,xyz[1,:2])

    def test_same_mask_increment_and_work(self):
        conn,xyz,t,ref,policies=cut.spec()
        rng=np.random.default_rng(88)
        v=rng.normal(size=xyz.shape)
        raw=rng.normal(size=conn.shape+(3,))
        for name,pol in policies.items():
            local=pol[58]
            labels,f,g=cut.restrict(conn,local,raw,2*raw)
            np.testing.assert_array_equal(labels,self.m.geometry(local[:9216])[1])
            np.testing.assert_allclose(f[1]-f[0],f[0])
            # Virtual work before and after summation to the common cut nodes.
            jump_test=np.zeros_like(v)
            jump_test[labels]=v[labels]
            for subset,assembled in [(local,f[0]),(~local,g[0])]:
                work1=np.sum(assembled*v[labels])
                work2=np.sum(raw[subset]*jump_test[conn[subset]])
                self.assertAlmostEqual(work1,work2,places=8)

    def test_original_deck_only_output_changed(self):
        inp=(HOME/'abaqus'/'D4_POSTUR.inp').read_bytes().replace(b'\r\n',b'\n')
        meta=json.loads((HOME/'inputs'/'sources.json').read_text())
        self.assertEqual(hashlib.sha256(inp).hexdigest(),meta['deck_sha256'])
        block=b', NFORC\n*ELEMENT OUTPUT, ELSET=PLY_ALL\nNFORC\n*NODE OUTPUT\nU, V, A\n'
        self.assertEqual(inp.count(block),1)
        old=inp.replace(block,b'\n')
        key=next(k for k in meta['member_sha256'] if k.endswith('POSTUR.inp'))
        self.assertEqual(hashlib.sha256(old).hexdigest(),meta['member_sha256'][key])

if __name__=='__main__':
    unittest.main(verbosity=2)
