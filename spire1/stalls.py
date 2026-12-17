"""Optional live combat fallback. Not used in pure-greedy benchmark or PPO."""
import numpy as np

class CombatProgress:
    """After 12 full turns without reducing visible enemy HP, temporarily sample.
    Count only ordinary combat input. A card selector always keeps its own legality.
    """
    def __init__(self,limit=12):
        self.limit=limit
        self.floor=None
        self.last_turn=-1
        self.best_hp=None
        self.triggers=0

    def stalled(self,obs):
        if not obs[7]:
            self.floor=None
            return False
        if obs[905]!=1:return False
        floor,turn=int(obs[3]),int(obs[902])
        monsters=obs[993:1253].reshape(5,52)
        hp=float(np.maximum(monsters[monsters[:,4]==0,1],0).sum())
        if floor!=self.floor or turn<self.last_turn or self.best_hp is None or hp<self.best_hp:
            self.floor,self.best_hp,self.since=floor,hp,turn
        self.last_turn=turn
        return turn-self.since>=self.limit

    def sample(self, logits, rng):
        self.triggers+=1
        legal=np.where(np.isfinite(logits))[0]
        if not len(legal):raise ValueError('combat lost all actions')
        z=logits[legal].astype(float)
        w=np.exp(z-z.max())
        return int(rng.choice(legal,p=.8*w/w.sum()+.2/len(legal)))
