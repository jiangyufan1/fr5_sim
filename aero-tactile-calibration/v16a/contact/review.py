"""Independent audit of archived arrays. No simulator or training starts."""
import csv
from common import *
from foundation_world import BASIS

def read(file):
    with open(HERE/file) as f:
        return list(csv.DictReader(f))

def normmax(x):
    return float(np.linalg.norm(x,axis=-1).max())

def check_arrays():
    z = np.load(HERE/'points.npz')
    a = z['raw'].reshape(300,300,3)
    idx = np.arange(300)
    assert np.array_equal(z['k']*60+z['i']*6+z['j'],idx)
    assert maxabs(a[...,:2])==0 and np.count_nonzero(a)==300
    assert maxabs(a[idx,idx,2]-z['expected'])<1e-9
    z = np.load(HERE/'static.npz')
    assert z['raw'].shape==(36,5,10,6,3)
    assert maxabs(z['raw'].sum((2,3))-z['local_expected'])<1e-9
    assert maxabs(z['F'].sum(1)+z['f'])<1e-9
    centre_moment=z['M']+np.cross(z['tip'][:,:,:3]-z['obj'][:,None,:3],z['F'])
    assert maxabs(centre_moment.sum(1)+z['m'])<1e-9
    z = np.load(HERE/'rotation.npz')
    axes = z['R']
    local = z['raw'].sum((2,3))
    assert maxabs(local-local[0])<1e-9
    assert maxabs(axes@local.transpose((0,2,1))-z['F'].transpose((0,2,1)))<1e-9
    assert maxabs(z['F'].sum(1)+z['f'])<1e-9
    assert maxabs(z['reaction']-z['f'])<1e-9
    assert np.isclose(axes[0,2,2],-1) and np.isclose(axes[-1,2,2],0)

def audit(archive,records):
    import os
    record_path=Path(os.environ.get('V15_TRAIN', HERE/'v15_train'))/archive['path']
    assert sha(record_path.read_bytes())==archive['sha256']
    z = np.load(record_path)
    raw = z['raw']
    wrench = z['wrench']
    tip = z['tip']
    q = tip[...,3:7]
    q = q/np.linalg.norm(q,axis=-1,keepdims=True)
    # Quaternion sandwich rotation of the two physical distal axes.
    def rotate(axis):
        u = 2*np.cross(q[...,1:],axis)
        return axis+q[...,:1]*u+np.cross(q[...,1:],u)
    expected = np.stack([rotate([1.,0,0]),rotate([0.,0,-1]),rotate([0.,1,0])],axis=-1)
    frame = Rot.from_quat(tip[...,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(expected.shape)@BASIS.T
    assert maxabs(expected-frame)<1e-10
    code = frame[...,[0,2]].swapaxes(-1,-2).reshape(-1,30).astype('f4')
    x,zz = np.moveaxis(code.reshape(-1,5,2,3),2,0)
    decoded = np.stack([x,np.cross(zz,x),zz],axis=-1)
    local = raw.sum((2,3),dtype='f4')
    reconstructed = np.einsum('tfij,tfj->tfi',decoded,local)
    pad_error = np.linalg.norm(reconstructed-wrench[:,:5,:3],axis=-1)
    force_error = normmax(-reconstructed.sum(1)-wrench[:,5,:3])
    projected = np.einsum('tfij,tfj->tfi',expected,raw.sum((2,3),dtype='f8'))
    archive_quantization = normmax(projected-wrench[:,:5,:3])
    c = -frame[...,2,2]
    np.savez_compressed(HERE/('orientation_'+archive['kind']+'.npz'),
                        orientation30=code,normal_up=c,force_error_N=pad_error)
    summary = dict(kind=archive['kind'],frames=len(tip),frame64=maxabs(expected-frame),
                   frame32=maxabs(decoded-expected),max_pad_error_N=float(pad_error.max()),
                   max_reaction_error_N=force_error,max_archive_quant_N=archive_quantization)
    reference_diag = np.column_stack([z[k] for k in ('depth','active_sites','sliding_sites','normal_changes',
                                      'interface_normal_N','negative_projection_N','interface_depth_m')])
    peaks=[]
    for row in records:
        k = int(row['k'])
        s = slice(k,k+96)
        name = HERE/'replay'/f"{archive['kind']}_{row['phase']}_{k}"
        with np.load(str(name)+'_state.npz') as state:
            tick = int(state['tick'])
            stamps = state['history'][...,6]
            assert tick == k and (np.abs(stamps)==tick).sum()==reference_diag[k-1,1]
            assert (stamps==-tick).sum()==reference_diag[k-1,2]
        with np.load(str(name)+'_windows.npz') as data:
            assert np.array_equal(data['raw'].astype('f4'),raw[s])
            assert np.array_equal(data['wrench'],wrench[s])
            assert np.array_equal(data['diag'],reference_diag[s])
            for field in ('raw','wrench','diag'):
                assert np.array_equal(data[field],data['full_'+field])
            if row['mode']=='full':
                assert row['reference_hash']==row['end_hash']
            else:
                delta = data[row['mode']+'_raw'].sum((2,3))-data['raw'].sum((2,3))
                peak = normmax(delta[...,:2])
                assert abs(peak-float(row['max_shear_per_pad_N']))<1e-12
                if row['mode']=='clear_history':
                    peaks.append(peak)
    assert len(records)==12 and len(peaks)==4
    summary.update(min_peak_N=min(peaks),max_peak_N=max(peaks))
    return summary

if __name__=='__main__':
    check_arrays()
    if '--arrays-only' in sys.argv:
        print('Checked 300 point contacts, static and rotation records.')
        sys.exit(0)
    rows=read('replay.csv')
    data = [audit(a,[r for r in rows if r['kind']==a['kind']]) for a in read('archives.csv')]
    assert len(data)==4
    save_csv('review.csv',data)
    report('review.json',dict(rows=len(rows),arrays_checked=True,poses=sum(r['frames'] for r in data)*5,
           **{k:max(r[k] for r in data) for k in list(data[0])[2:7]}))
