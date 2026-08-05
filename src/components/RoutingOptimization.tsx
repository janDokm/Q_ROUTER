import { useCallback, useEffect, useRef, useState } from 'react'
import { Loader } from '@googlemaps/js-api-loader'

// ------------------------------------------------------------------ //
// Types
// ------------------------------------------------------------------ //

interface LatLng {
  lat: number
  lng: number
}

interface RouteResult {
  path: LatLng[]
  method: string
  node_count: number
  fallback: boolean
}

// ------------------------------------------------------------------ //
// Map style — Google Maps night mode
// ------------------------------------------------------------------ //

const NIGHT_STYLE: google.maps.MapTypeStyle[] = [
  { elementType: 'geometry', stylers: [{ color: '#242f3e' }] },
  { elementType: 'labels.text.stroke', stylers: [{ color: '#242f3e' }] },
  { elementType: 'labels.text.fill', stylers: [{ color: '#746855' }] },
  { featureType: 'administrative.locality', elementType: 'labels.text.fill', stylers: [{ color: '#d59563' }] },
  { featureType: 'poi', elementType: 'labels.text.fill', stylers: [{ color: '#d59563' }] },
  { featureType: 'poi.park', elementType: 'geometry', stylers: [{ color: '#263c3f' }] },
  { featureType: 'poi.park', elementType: 'labels.text.fill', stylers: [{ color: '#6b9a76' }] },
  { featureType: 'road', elementType: 'geometry', stylers: [{ color: '#38414e' }] },
  { featureType: 'road', elementType: 'geometry.stroke', stylers: [{ color: '#212a37' }] },
  { featureType: 'road', elementType: 'labels.text.fill', stylers: [{ color: '#9ca5b3' }] },
  { featureType: 'road.highway', elementType: 'geometry', stylers: [{ color: '#746855' }] },
  { featureType: 'road.highway', elementType: 'geometry.stroke', stylers: [{ color: '#1f2835' }] },
  { featureType: 'road.highway', elementType: 'labels.text.fill', stylers: [{ color: '#f3d19c' }] },
  { featureType: 'transit', elementType: 'geometry', stylers: [{ color: '#2f3948' }] },
  { featureType: 'transit.station', elementType: 'labels.text.fill', stylers: [{ color: '#d59563' }] },
  { featureType: 'water', elementType: 'geometry', stylers: [{ color: '#17263c' }] },
  { featureType: 'water', elementType: 'labels.text.fill', stylers: [{ color: '#515c6d' }] },
  { featureType: 'water', elementType: 'labels.text.stroke', stylers: [{ color: '#17263c' }] },
]

// ------------------------------------------------------------------ //
// Component
// ------------------------------------------------------------------ //

export default function RoutingOptimization() {
  const mapDivRef = useRef<HTMLDivElement>(null)
  const googleRef = useRef<typeof google | null>(null)
  const mapRef = useRef<google.maps.Map | null>(null)
  const originInputRef = useRef<HTMLInputElement>(null)
  const destInputRef = useRef<HTMLInputElement>(null)
  const dqnPolylineRef = useRef<google.maps.Polyline | null>(null)
  const googlePolylineRef = useRef<google.maps.Polyline | null>(null)
  const originMarkerRef = useRef<google.maps.Marker | null>(null)
  const destMarkerRef = useRef<google.maps.Marker | null>(null)

  const [mapReady, setMapReady] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [routeResult, setRouteResult] = useState<RouteResult | null>(null)
  const [originLatLng, setOriginLatLng] = useState<LatLng | null>(null)
  const [destLatLng, setDestLatLng] = useState<LatLng | null>(null)

  // ------------------------------------------------------------------ //
  // Bootstrap Google Maps + Places Autocomplete
  // ------------------------------------------------------------------ //

  useEffect(() => {
    const apiKey = import.meta.env.VITE_GOOGLE_MAPS_API_KEY as string | undefined

    if (!apiKey) {
      setError('VITE_GOOGLE_MAPS_API_KEY is not set. Copy .env.example → .env and add your key.')
      return
    }

    const loader = new Loader({
      apiKey,
      version: 'weekly',
      libraries: ['places'],
    })

    loader.load().then((g) => {
      googleRef.current = g

      if (!mapDivRef.current) return

      const map = new g.maps.Map(mapDivRef.current, {
        center: { lat: 3.139, lng: 101.6869 },
        zoom: 13,
        styles: NIGHT_STYLE,
        disableDefaultUI: false,
        zoomControl: true,
        streetViewControl: false,
        mapTypeControl: false,
        fullscreenControl: false,
      })
      mapRef.current = map
      setMapReady(true)

      // Origin autocomplete
      if (originInputRef.current) {
        const acOrigin = new g.maps.places.Autocomplete(originInputRef.current, {
          fields: ['geometry', 'name'],
        })
        acOrigin.addListener('place_changed', () => {
          const place = acOrigin.getPlace()
          if (place.geometry?.location) {
            setOriginLatLng({
              lat: place.geometry.location.lat(),
              lng: place.geometry.location.lng(),
            })
          }
        })
      }

      // Destination autocomplete
      if (destInputRef.current) {
        const acDest = new g.maps.places.Autocomplete(destInputRef.current, {
          fields: ['geometry', 'name'],
        })
        acDest.addListener('place_changed', () => {
          const place = acDest.getPlace()
          if (place.geometry?.location) {
            setDestLatLng({
              lat: place.geometry.location.lat(),
              lng: place.geometry.location.lng(),
            })
          }
        })
      }
    }).catch((err) => {
      setError(`Failed to load Google Maps: ${err.message}`)
    })
  }, [])

  // ------------------------------------------------------------------ //
  // Route computation
  // ------------------------------------------------------------------ //

  const computeRoute = useCallback(async () => {
    const g = googleRef.current
    const map = mapRef.current
    if (!g || !map || !originLatLng || !destLatLng) return

    setIsLoading(true)
    setError(null)
    setRouteResult(null)

    // ---- 1. Fetch DQN route from Python backend ----
    let dqnData: RouteResult
    try {
      const res = await fetch('/api/dqn-route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ origin: originLatLng, destination: destLatLng }),
      })
      if (!res.ok) {
        const detail = await res.json().catch(() => ({ detail: res.statusText }))
        throw new Error(detail.detail ?? res.statusText)
      }
      dqnData = await res.json() as RouteResult
    } catch (err) {
      setError(`Backend error: ${err instanceof Error ? err.message : String(err)}`)
      setIsLoading(false)
      return
    }

    setRouteResult(dqnData)

    // ---- 2. Clear previous overlays ----
    dqnPolylineRef.current?.setMap(null)
    googlePolylineRef.current?.setMap(null)
    originMarkerRef.current?.setMap(null)
    destMarkerRef.current?.setMap(null)

    // ---- 3. Draw DQN path — gold polyline ----
    dqnPolylineRef.current = new g.maps.Polyline({
      path: dqnData.path,
      strokeColor: '#FFD700',
      strokeOpacity: 0.95,
      strokeWeight: 6,
      zIndex: 3,
      map,
    })

    // ---- 4. Draw Google standard route — gray polyline ----
    const directionsService = new g.maps.DirectionsService()
    directionsService.route(
      {
        origin: originLatLng,
        destination: destLatLng,
        travelMode: g.maps.TravelMode.DRIVING,
      },
      (result, status) => {
        if (status === 'OK' && result) {
          const googlePath = result.routes[0].overview_path.map((p) => ({
            lat: p.lat(),
            lng: p.lng(),
          }))
          googlePolylineRef.current = new g.maps.Polyline({
            path: googlePath,
            strokeColor: '#9E9E9E',
            strokeOpacity: 0.7,
            strokeWeight: 4,
            zIndex: 2,
            map,
          })
        }
      },
    )

    // ---- 5. Origin / destination markers ----
    originMarkerRef.current = new g.maps.Marker({
      position: originLatLng,
      map,
      title: 'Origin',
      label: { text: 'A', color: '#0f1117', fontWeight: 'bold', fontSize: '13px' },
      icon: {
        path: g.maps.SymbolPath.CIRCLE,
        scale: 10,
        fillColor: '#FFD700',
        fillOpacity: 1,
        strokeColor: '#0f1117',
        strokeWeight: 2,
      },
    })

    destMarkerRef.current = new g.maps.Marker({
      position: destLatLng,
      map,
      title: 'Destination',
      label: { text: 'B', color: '#0f1117', fontWeight: 'bold', fontSize: '13px' },
      icon: {
        path: g.maps.SymbolPath.CIRCLE,
        scale: 10,
        fillColor: '#FFD700',
        fillOpacity: 1,
        strokeColor: '#0f1117',
        strokeWeight: 2,
      },
    })

    // ---- 6. Fit map to DQN path ----
    if (dqnData.path.length > 1) {
      const bounds = new g.maps.LatLngBounds()
      dqnData.path.forEach((p) => bounds.extend(p))
      map.fitBounds(bounds, { top: 60, right: 60, bottom: 60, left: 60 })
    }

    setIsLoading(false)
  }, [originLatLng, destLatLng])

  // ------------------------------------------------------------------ //
  // Helpers
  // ------------------------------------------------------------------ //

  function methodBadgeClass(method: string, fallback: boolean): string {
    if (fallback || method === 'dijkstra_fallback') return 'method-badge fallback'
    if (method === 'dijkstra') return 'method-badge dijkstra'
    return 'method-badge dqn'
  }

  function methodLabel(method: string, fallback: boolean): string {
    if (fallback) return 'DQN → Dijkstra fallback'
    if (method === 'dijkstra') return 'Dijkstra (reference)'
    if (method === 'same_node') return 'Same node'
    return 'DQN Inference'
  }

  const canCompute = !!originLatLng && !!destLatLng && mapReady && !isLoading

  // ------------------------------------------------------------------ //
  // Render
  // ------------------------------------------------------------------ //

  return (
    <div className="routing-container">
      {/* ── Controls panel ── */}
      <aside className="controls-panel">
        <div className="panel-header">
          <h1>Q-Router</h1>
          <p>Deep Q-Network · OSMnx · PyTorch</p>
        </div>

        <div className="panel-body">
          {/* Origin */}
          <div className="input-group">
            <span className="input-label">Origin</span>
            <input
              ref={originInputRef}
              className={`location-input${originLatLng ? ' has-value' : ''}`}
              type="text"
              placeholder="Enter starting location…"
            />
          </div>

          {/* Destination */}
          <div className="input-group">
            <span className="input-label">Destination</span>
            <input
              ref={destInputRef}
              className={`location-input${destLatLng ? ' has-value' : ''}`}
              type="text"
              placeholder="Enter destination…"
            />
          </div>

          {/* Compute button */}
          <button
            className={`compute-btn${isLoading ? ' loading' : ''}`}
            onClick={computeRoute}
            disabled={!canCompute}
          >
            {isLoading ? '' : 'Find Optimal Route'}
          </button>

          {/* Error */}
          {error && <div className="error-banner">{error}</div>}

          {/* Route info */}
          {routeResult && (
            <div className="route-info-card">
              <span className="route-info-title">Route Details</span>
              <div className="route-stat">
                <span className="route-stat-label">Algorithm</span>
                <span className={methodBadgeClass(routeResult.method, routeResult.fallback)}>
                  {methodLabel(routeResult.method, routeResult.fallback)}
                </span>
              </div>
              <div className="route-stat">
                <span className="route-stat-label">Graph nodes</span>
                <span className="route-stat-value">{routeResult.node_count.toLocaleString()}</span>
              </div>
            </div>
          )}

          <div className="divider" />

          {/* Legend */}
          <div className="legend">
            <span className="legend-title">Map Legend</span>
            <div className="legend-item">
              <span className="legend-line gold" />
              DQN / AI Route
            </div>
            <div className="legend-item">
              <span className="legend-line gray" />
              Google Reference Route
            </div>
          </div>

          <div className="divider" />

          {/* Hint */}
          <p className="hint-text">
            Select locations inside <strong>Kuala Lumpur, Malaysia</strong>.
            Train the model first with <strong>python train.py</strong> for better routes.
          </p>
        </div>
      </aside>

      {/* ── Map ── */}
      {!mapReady && !error && <div className="map-loading">Loading map…</div>}
      <div
        ref={mapDivRef}
        className="map-container"
        style={{ display: mapReady ? 'block' : 'none' }}
      />
    </div>
  )
}
