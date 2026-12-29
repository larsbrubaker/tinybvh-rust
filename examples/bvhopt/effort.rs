//! ApplyProfileRung changes only search effort. Explicit values, including
//! zero, take precedence over every rung. None runs the isolated schedule.
use super::Schedule;

#[derive(Clone, Copy, Debug)]
pub enum Profile {
    Fast,
    Hq,
    Extreme,
}

#[derive(Clone, Copy, Default)]
pub struct Effort {
    pub rounds: Option<u32>,
    pub reinsert: Option<u32>,
    pub sweeps: Option<u32>,
    pub sizes: Option<(usize, usize)>,
    pub exact: Option<usize>,
    pub rebuild: Option<usize>,
    pub attempts: Option<u32>,
    pub agglom: Option<usize>,
    pub anneal: Option<f32>,
}

impl Effort {
    pub fn apply(self, s: &mut Schedule<'_>, rung: Option<Profile>) {
        let (rounds, reinsert, sweeps, sizes, exact, rebuild, attempts, agglom, anneal) = match rung
        {
            Some(Profile::Fast) => (4, 25, 1, (7, 7), 0, 0, s.rebuild.attempts, 0, 0.),
            Some(Profile::Hq) => (16, 100, 2, (7, 10), 12, 0, s.rebuild.attempts, 24, 0.02),
            Some(Profile::Extreme) => (32, 200, 3, (9, 12), 14, 64, 8, 48, 0.05),
            None => (
                s.rounds,
                s.reinsert,
                s.sweeps,
                s.sizes,
                s.exact,
                s.rebuild.limit,
                s.rebuild.attempts,
                s.agglom,
                s.anneal,
            ),
        };
        s.rounds = self.rounds.unwrap_or(rounds);
        s.reinsert = self.reinsert.unwrap_or(reinsert);
        s.sweeps = self.sweeps.unwrap_or(sweeps);
        s.sizes = self.sizes.unwrap_or(sizes);
        s.exact = self.exact.unwrap_or(exact);
        s.rebuild.limit = self.rebuild.unwrap_or(rebuild);
        s.rebuild.attempts = self.attempts.unwrap_or(attempts);
        s.agglom = self.agglom.unwrap_or(agglom);
        s.anneal = self.anneal.unwrap_or(anneal);
    }
}
