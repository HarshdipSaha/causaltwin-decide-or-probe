import pytest

from causaltwin.mechanism_evaluation import summarize, retain_reference


def output(risk,pred):
    return dict(true_risk=risk,model_risk=pred,absolute_risk_error=abs(risk-pred),
                success=risk<=.15,harm=False,action=True,missed_recoverable=risk>.15,
                cost=1.,seconds=.1,kind='DECIDE')


def test_all_attempted_denominator_retains_exclusions_and_policy_errors():
    records=[{'seed':1,'stratum':'low_ambiguity','policies':{
        'linear':output(.2,.01),'nonlinear':output(.1,.02)}},
        {'seed':2,'stratum':'high_ambiguity','excluded':True,'policies':{}},
        {'seed':3,'stratum':'latent_confounding','policies':{
         'linear':output(.3,.02),'nonlinear':{'error':'unstable'}}}]
    summary=summarize(records)
    assert summary['attempted']==3
    assert summary['excluded']==1
    assert summary['policies']['nonlinear']['errors']==1
    assert summary['policies']['nonlinear']['operational_risk_exclusions_errors_as_failure']['mean']==pytest.approx(.7)
    assert summary['paired_nonlinear_minus_linear']['true_risk']['mean']==pytest.approx(-.1)
    assert summary['paired_nonlinear_minus_linear']['true_risk']['n']==1


def test_retaining_reference_prevents_optimistic_no_change():
    import numpy as np
    # First column is no change; second is a candidate cooling command.
    reference=np.array([[.8,.01]])
    optimistic=np.array([[0.,0.]])
    output=retain_reference(reference,optimistic,np.array([1.]),[('u_chw',.6,.1)])
    assert output['fix']==['u_chw',.6,.1]
    assert output['kind']=='DECIDE'
    assert output['model_risk']==pytest.approx(.01)


def test_fallback_is_an_executed_choice_and_can_choose_no_change():
    import numpy as np
    reference=np.array([[.5,.8]])
    optimistic=np.array([[0.,.1]])
    output=retain_reference(reference,optimistic,np.array([1.]),[('u_chw',.6,.1)])
    assert output['kind']=='UNVERIFIED'
    assert output['fix'] is None
    assert output['model_risk']==pytest.approx(.5)
