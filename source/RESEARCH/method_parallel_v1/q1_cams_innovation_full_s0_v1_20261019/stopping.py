class EarlyStopping:
    def __init__(self,patience=4):
        self.patience=patience;self.best=float('inf');self.best_step=None;self.bad=0
    def update(self,value,step):
        import math
        if not math.isfinite(value):raise FloatingPointError('nonfinite validation')
        improved=value<self.best
        if improved:self.best=value;self.best_step=step;self.bad=0
        elif step>0:self.bad+=1
        return improved,self.bad>=self.patience
