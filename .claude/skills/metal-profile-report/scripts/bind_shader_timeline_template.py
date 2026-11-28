"""Write a task-local Metal System Trace template that can record named shader time.

The installed template ships with shaderprofiler=false and a fixed
counterdeviceinternal that is not the current GPU (registry IDs change across
boots, so read it every time). The installed template is never modified. Stdlib only.

    python3 bind_shader_timeline_template.py OUT.tracetemplate
"""
import json, plistlib, re, subprocess, sys
from pathlib import Path

INSTALLED = Path('/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/'
                 'GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate')


def gpu_registry_id():
    out = subprocess.run(['ioreg', '-r', '-d', '1', '-c', 'IOAccelerator', '-w0'],
                         capture_output=True, text=True, check=True).stdout
    ids = sorted(set(re.findall(r'<class AGXAccelerator\w*, id (0x[0-9a-f]+)', out)))
    assert len(ids) == 1, f'expected one Apple GPU, found {ids}'
    return int(ids[0], 16)


def recording_state(data):
    objects = data['$objects']
    ref = lambda v: objects[v.data] if isinstance(v, plistlib.UID) else v
    control = ref(ref(data['$top']['templateRunCommand'])['_recordingControlState'])
    state = ref(control['state'])
    return state, {ref(k): ref(v) for k, v in zip(state['NS.keys'], state['NS.objects'])}


def write_template(out):
    data = plistlib.loads(INSTALLED.read_bytes())
    assert data['$archiver'] == 'NSKeyedArchiver'
    state, before = recording_state(data)
    keys = [data['$objects'][k.data] for k in state['NS.keys']]
    device = gpu_registry_id()
    for key, value in (('shaderprofiler', True), ('counterdeviceinternal', device)):
        data['$objects'].append(value)   # append: archived objects such as False are shared by many keys
        state['NS.objects'][keys.index(key)] = plistlib.UID(len(data['$objects']) - 1)
    out.write_bytes(plistlib.dumps(data, fmt=plistlib.FMT_BINARY))
    _, after = recording_state(plistlib.loads(out.read_bytes()))
    changed = sorted(k for k in before if before[k] != after[k])
    assert after['shaderprofiler'] is True and after['counterdeviceinternal'] == device
    assert set(changed) <= {'shaderprofiler', 'counterdeviceinternal'}, changed
    return {'template': str(out), 'installed': str(INSTALLED), 'gpu_registry_id': device,
            'installed_counterdeviceinternal': before['counterdeviceinternal'], 'changed': changed}


if __name__ == '__main__':
    print(json.dumps(write_template(Path(sys.argv[1])), indent=2))
