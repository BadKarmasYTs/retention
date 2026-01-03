const express = require('express')
const axios = require('axios')
const cors = require('cors')
const path = require('path')
const fs = require('fs')
const app = express()
app.use(cors())
app.use(express.json())
app.use(express.static(path.join(__dirname, 'public')))
const DATA_DIR = path.join(__dirname, 'data')
if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR)
const DATA_FILE = path.join(DATA_DIR, 'dataset.csv')
const LABEL_FILE = path.join(DATA_DIR, 'labels.csv')
const COEFF_FILE = path.join(__dirname, 'coefficients.json')
let linearModel = null
if (fs.existsSync(COEFF_FILE)) {
  try { linearModel = JSON.parse(fs.readFileSync(COEFF_FILE, 'utf8')) } catch (e) { linearModel = null }
}
function extractPlaceId(url) {
  let m = url.match(/\/games\/(\d+)/)
  if (m) return m[1]
  m = url.match(/\/places\/(\d+)/)
  if (m) return m[1]
  m = url.match(/(\d{5,})/)
  if (m) return m[1]
  return null
}
async function getUniverseIdFromPlace(placeId) {
  try {
    let r = await axios.get(`https://apis.roblox.com/universes/v1/places/${placeId}/universe`, { timeout: 7000 })
    if (r.data && r.data.universeId) return r.data.universeId
  } catch (e) {}
  try {
    let r2 = await axios.get(`https://games.roblox.com/v1/games/multiget-place-details?placeIds=${placeId}`, { timeout: 7000 })
    if (r2.data && Array.isArray(r2.data) && r2.data[0] && r2.data[0].universeId) return r2.data[0].universeId
  } catch (e) {}
  return null
}
async function fetchGameStats(universeId) {
  let out = {}
  let g = await axios.get(`https://games.roblox.com/v1/games?universeIds=${universeId}`, { timeout: 7000 }).then(r => r.data).catch(() => null)
  if (g && g.data && g.data[0]) {
    let d = g.data[0]
    out.visits = d.visits || 0
    out.playing = d.playing || 0
    out.maxPlayers = d.maxPlayers || 0
    out.name = d.name || ''
    out.creator = d.creator && d.creator.name ? d.creator.name : ''
    out.timeCreated = d.timeCreated || ''
    out.updated = d.updated || ''
  } else {
    out.visits = 0
    out.playing = 0
    out.maxPlayers = 0
    out.name = ''
    out.creator = ''
    out.timeCreated = ''
    out.updated = ''
  }
  let v = await axios.get(`https://games.roblox.com/v1/games/votes?universeIds=${universeId}`, { timeout: 7000 }).then(r => r.data).catch(() => null)
  if (v && v.data && v.data[0]) {
    out.upVotes = v.data[0].upVotes || 0
    out.downVotes = v.data[0].downVotes || 0
  } else {
    out.upVotes = 0
    out.downVotes = 0
  }
  let fav = await axios.get(`https://games.roblox.com/v1/games/${universeId}/favorites/count`, { timeout: 7000 }).then(r => r.data).catch(() => null)
  out.favorites = (fav && fav.count) ? fav.count : Math.round(out.visits * 0.01)
  return out
}
function computeFeatures(stats) {
  let visits = Math.max(1, stats.visits || 1)
  let playing = Math.max(0, stats.playing || 0)
  let favorites = Math.max(0, stats.favorites || 0)
  let up = Math.max(0, stats.upVotes || 0)
  let down = Math.max(0, stats.downVotes || 0)
  let upRatio = (up + down) > 0 ? up / (up + down) : 0.85
  let playVisitRatio = playing / visits
  let favPerVisit = favorites / visits
  return {
    visits,
    playing,
    favorites,
    up,
    down,
    upRatio,
    playVisitRatio,
    favPerVisit,
    logVisits: Math.log10(visits + 1),
    logPlaying: Math.log10(playing + 1)
  }
}
function heuristicPredict(features) {
  let score = 0
  score += features.logVisits * 0.25
  score += features.logPlaying * 0.35
  score += features.upRatio * 2.5
  score += features.favPerVisit * 10
  score += features.playVisitRatio * 10
  score = Math.max(0, Math.min(100, score * 6))
  let day1 = Math.max(0.5, Math.min(60, 5 + score * 0.35))
  let day7 = Math.max(0.2, Math.min(30, day1 * 0.35))
  return { score: Math.round(score * 100) / 100, day1: Math.round(day1 * 100) / 100, day7: Math.round(day7 * 100) / 100 }
}
function modelPredict(features) {
  if (!linearModel || !linearModel.features || !linearModel.intercept_day1) return null
  let f = []
  for (let k of linearModel.features) f.push(features[k] || 0)
  let d1 = linearModel.intercept_day1
  for (let i = 0; i < linearModel.features.length; i++) d1 += linearModel.coef_day1[i] * f[i]
  let d7 = linearModel.intercept_day7
  for (let i = 0; i < linearModel.features.length; i++) d7 += linearModel.coef_day7[i] * f[i]
  return { day1: Math.max(0, d1), day7: Math.max(0, d7), score: Math.max(0, (d1 * 1.5)) }
}
function appendCsvRow(file, row) {
  let exists = fs.existsSync(file)
  let line = row.join(',') + '\n'
  if (!exists) {
    fs.writeFileSync(file, line)
  } else {
    fs.appendFileSync(file, line)
  }
}
app.post('/api/predict', async (req, res) => {
  try {
    let url = req.body && req.body.url ? String(req.body.url) : ''
    let placeId = extractPlaceId(url)
    if (!placeId) return res.status(400).json({ error: 'Could not find placeId in URL' })
    let universeId = await getUniverseIdFromPlace(placeId)
    if (!universeId) return res.status(400).json({ error: 'Could not resolve universeId' })
    let stats = await fetchGameStats(universeId)
    let features = computeFeatures(stats)
    let modelPred = modelPredict(features)
    let pred = modelPred || heuristicPredict(features)
    let ts = new Date().toISOString()
    let datasetRow = [
      ts,
      placeId,
      universeId,
      stats.name.replace(/,/g, ' '),
      stats.creator.replace(/,/g, ' '),
      features.visits,
      features.playing,
      features.favorites,
      features.up,
      features.down,
      features.upRatio,
      features.playVisitRatio,
      features.favPerVisit,
      pred.score,
      pred.day1,
      pred.day7
    ]
    if (!fs.existsSync(DATA_FILE)) {
      let header = ['timestamp','placeId','universeId','name','creator','visits','playing','favorites','upVotes','downVotes','upRatio','playVisitRatio','favPerVisit','predScore','predDay1','predDay7'].join(',') + '\n'
      fs.writeFileSync(DATA_FILE, header)
    }
    appendCsvRow(DATA_FILE, datasetRow)
    return res.json({ placeId, universeId, stats, features, pred, modelLoaded: !!linearModel })
  } catch (err) {
    return res.status(500).json({ error: 'internal error', details: String(err) })
  }
})
app.post('/api/label', (req, res) => {
  try {
    let body = req.body || {}
    let placeId = body.placeId || ''
    let universeId = body.universeId || ''
    let day1 = Number(body.day1 || 0)
    let day7 = Number(body.day7 || 0)
    if (!placeId || !universeId) return res.status(400).json({ error: 'placeId and universeId required' })
    let ts = new Date().toISOString()
    if (!fs.existsSync(LABEL_FILE)) {
      let header = ['timestamp','placeId','universeId','day1','day7'].join(',') + '\n'
      fs.writeFileSync(LABEL_FILE, header)
    }
    let row = [ts, placeId, universeId, day1, day7]
    appendCsvRow(LABEL_FILE, row)
    return res.json({ ok: true })
  } catch (e) {
    return res.status(500).json({ error: String(e) })
  }
})
app.get('/api/download/dataset', (req, res) => {
  if (!fs.existsSync(DATA_FILE)) return res.status(404).send('no dataset')
  res.download(DATA_FILE)
})
app.get('/api/download/labels', (req, res) => {
  if (!fs.existsSync(LABEL_FILE)) return res.status(404).send('no labels')
  res.download(LABEL_FILE)
})
app.post('/api/reload-model', (req, res) => {
  if (fs.existsSync(COEFF_FILE)) {
    try {
      linearModel = JSON.parse(fs.readFileSync(COEFF_FILE, 'utf8'))
      return res.json({ ok: true })
    } catch (e) {
      return res.status(500).json({ error: 'failed to parse model' })
    }
  } else {
    linearModel = null
    return res.json({ ok: true, message: 'no coefficients file' })
  }
})
app.get('/api/health', (req, res) => {
  res.json({ ok: true })
})
const PORT = process.env.PORT || 3000
app.listen(PORT)
