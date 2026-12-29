import json
import pytest
from regression_comparison import classify, compare


@pytest.mark.parametrize('old,new,comparable,expected', [
    (None, {'verdict':'PASS'}, True, 'additional'),
    ({'verdict':'PASS'}, None, True, 'missing'),
    ({'verdict':'PASS'}, {'verdict':'FAIL'}, True, 'regression'),
    ({'verdict':'FAIL'}, {'verdict':'PASS'}, True, 'improvement'),
    ({'verdict':'PASS'}, {'verdict':'PASS'}, True, 'unchanged'),
    ({'verdict':'PASS'}, {'error':'UnsupportedAcquisitionError: EPI-like'}, True, 'unsupported'),
    ({'verdict':'PASS'}, {'error':'UnsupportedAcquisitionError:'}, True, 'regression'),
    ({'verdict':'FAIL'}, {'verdict':'unsupported'}, True, 'regression'),
    ({'verdict':'PASS'}, {'verdict':'PASS'}, False, 'not comparable'),
])
def test_classification_preserves_all_outcomes(old,new,comparable,expected):
    assert classify(old,new,comparable)==expected


def test_comparison_is_deterministic_and_inputs_unchanged(tmp_path):
    inputs=tmp_path/'inputs'; inputs.mkdir()
    rows=[{'id':'A-one','tier':'A','verdict':'PASS','seconds':2.5}]
    paths=[inputs/'baseline.json',inputs/'v2.json']
    runs=[tmp_path/'old'/'cases',tmp_path/'new'/'cases']
    for path,run in zip(paths,runs):
        path.write_text(json.dumps(rows))
        case=run/'A-one'; case.mkdir(parents=True)
        for name in ('case.json','payload.json'):
            (case/name).write_text(json.dumps({'geometry':{'matrix':[7,5]}}))
    before=[p.read_bytes() for p in paths]
    a,b=tmp_path/'report_a',tmp_path/'report_b'
    assert compare(*paths,*runs,a)['counts']=={'unchanged':1}
    compare(*paths,*runs,b)
    assert (a/'comparison.json').read_bytes()==(b/'comparison.json').read_bytes()
    assert before==[p.read_bytes() for p in paths]
    with pytest.raises(ValueError,match='already exists'):
        compare(*paths,*runs,a)
    paths[1].write_text(json.dumps(rows+rows))
    with pytest.raises(ValueError,match='duplicate'):
        compare(*paths,*runs,tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
