// Token positions and both endpoints of an outcome span are zero-based.
// elapsedSeconds[i] is the release matcher's clock after consuming token i.
// A gap taking the clock past a horizon is itself outside that horizon.
const requests = new Map();

function expandDraw({ ids, clock, events }) {
  const elapsedSeconds = [];
  let nextChange = 0;
  let seconds = 0;
  for (let i = 0; i < ids.length; i++) {
    if (clock[nextChange]?.[0] === i) {
      seconds = clock[nextChange][1];
      nextChange++;
    }
    elapsedSeconds.push(seconds);
  }
  return {
    tokenIds: ids,
    elapsedSeconds,
    events: events.map(([start, end, key]) => ({ start, end, key })),
  };
}

async function fetchPatient(patientId) {
  const url = new URL('./forecast-tokens/' + patientId + '.json', import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error('Could not load sampled tokens for ' + patientId);
  const data = await response.json();
  if (data.version !== 1 || data.patientId !== patientId) throw new Error('Unexpected forecast token file');
  return { patientId, draws: data.draws.map(expandDraw) };
}

export async function loadForecastTokens(patientId) {
  if (!/^ED-(0[1-9]|[12][0-9]|3[0-2])$/.test(patientId)) throw new Error('Unknown forecast patient');
  if (!requests.has(patientId)) {
    requests.set(patientId, fetchPatient(patientId).catch(error => {
      requests.delete(patientId);
      throw error;
    }));
  }
  return requests.get(patientId);
}
