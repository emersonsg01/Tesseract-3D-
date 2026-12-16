// Prancheta 3D: mostra a variante escolhida sobre uma grade de desenho técnico.
import { Canvas, useThree } from "@react-three/fiber";
import { ContactShadows, Grid, OrbitControls } from "@react-three/drei";
import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { MeshType } from "../api";
import type { ViewMode } from "../draft";

interface Props {
  previewUrl: string | null;
  edgesUrl: string | null;
  meshType: MeshType | null;
  mode: ViewMode;
  frameKey: string;
  onState?: (s: { loading: boolean; error: string | null }) => void;
}

function cssColor(name: string, fallback: string) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function useThemeColors() {
  const read = () => ({
    cell: cssColor("--grid-cell", "#C9D6E5"),
    section: cssColor("--grid-section", "#7A96B8"),
    edge: cssColor("--edge-line", "#344A64"),
    clay: cssColor("--clay", "#8DA3BF"),
    ink: cssColor("--color-text", "#1C2733"),
  });
  const [colors, setColors] = useState(read);
  useEffect(() => {
    const update = () => setColors(read());
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    media.addEventListener("change", update);
    const observer = new MutationObserver(update);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      media.removeEventListener("change", update);
      observer.disconnect();
    };
  }, []);
  return colors;
}

interface Loaded {
  scene: THREE.Group;
  scale: number;
  offset: THREE.Vector3;
  height: number;
  radius: number;
  hasColor: boolean;
}

function disposeScene(root: THREE.Object3D) {
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.geometry.dispose();
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      mats.forEach((m) => m.dispose());
    }
  });
}

function useModel(url: string | null, onState?: Props["onState"]) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  useEffect(() => {
    if (!url) {
      setLoaded(null);
      onState?.({ loading: false, error: null });
      return;
    }
    let cancelled = false;
    onState?.({ loading: true, error: null });
    new GLTFLoader().load(
      url,
      (gltf) => {
        if (cancelled) {
          disposeScene(gltf.scene);
          return;
        }
        const scene = gltf.scene;
        let hasColor = false;
        scene.traverse((o) => {
          const mesh = o as THREE.Mesh;
          if (mesh.isMesh) {
            if (mesh.geometry.getAttribute("color")) hasColor = true;
            if (!mesh.geometry.getAttribute("normal")) mesh.geometry.computeVertexNormals();
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            mats.forEach((m) => {
              const std = m as THREE.MeshStandardMaterial;
              if (std.map || std.color?.getHex() !== 0xffffff) hasColor = true;
            });
          }
        });
        const box = new THREE.Box3().setFromObject(scene);
        const size = box.getSize(new THREE.Vector3());
        const scale = 2 / Math.max(size.x, size.y, size.z, 1e-6);
        const center = box.getCenter(new THREE.Vector3());
        const offset = new THREE.Vector3(-center.x, -box.min.y, -center.z);
        setLoaded((prev) => {
          if (prev) disposeScene(prev.scene);
          return { scene, scale, offset, height: size.y * scale, radius: (size.length() * scale) / 2, hasColor };
        });
        onState?.({ loading: false, error: null });
      },
      undefined,
      () => {
        if (!cancelled) onState?.({ loading: false, error: "Não consegui abrir o modelo." });
      },
    );
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [url]);
  return loaded;
}

function useEdges(url: string | null, enabled: boolean) {
  const [geometry, setGeometry] = useState<THREE.BufferGeometry | null>(null);
  useEffect(() => {
    if (!url || !enabled) return;
    let cancelled = false;
    fetch(url)
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(String(r.status)))))
      .then((buf) => {
        if (cancelled) return;
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf), 3));
        setGeometry((prev) => {
          prev?.dispose();
          return g;
        });
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [url, enabled]);
  useEffect(() => () => geometry?.dispose(), [geometry]);
  return enabled ? geometry : null;
}

function Model(props: { loaded: Loaded; edges: THREE.BufferGeometry | null; mode: ViewMode; meshType: MeshType | null; colors: ReturnType<typeof useThemeColors> }) {
  const { loaded, edges, mode, meshType, colors } = props;
  const invalidate = useThree((s) => s.invalidate);
  const faceted = meshType === "lowpoly" || meshType === "stylized" || meshType === "voxel";

  const clay = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(colors.clay),
        roughness: 0.82,
        metalness: 0.02,
        flatShading: faceted,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      }),
    [colors.clay, faceted],
  );
  useEffect(() => () => clay.dispose(), [clay]);

  // guarda os materiais originais para alternar entre cor e argila
  const originals = useMemo(() => {
    const map = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
    loaded.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) map.set(mesh, mesh.material);
    });
    return map;
  }, [loaded]);

  useEffect(() => {
    const useClay = mode !== "color" || !loaded.hasColor;
    originals.forEach((material, mesh) => {
      mesh.material = useClay ? clay : material;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      mats.forEach((m) => {
        (m as THREE.MeshStandardMaterial).flatShading = faceted;
        m.needsUpdate = true;
      });
    });
    invalidate();
  }, [mode, clay, originals, loaded, faceted, invalidate]);

  return (
    <group scale={loaded.scale}>
      <group position={loaded.offset}>
        <primitive object={loaded.scene} />
        {mode === "wire" && edges && (
          <lineSegments geometry={edges}>
            <lineBasicMaterial color={colors.edge} transparent opacity={0.7} />
          </lineSegments>
        )}
      </group>
    </group>
  );
}

function Framer({ frameKey, height, radius }: { frameKey: string; height: number; radius: number }) {
  // só reenquadra ao abrir outro modelo ou pedir; trocar de variante mantém a câmera
  const rounded = Math.round(height * 10) / 10;
  const r = Math.round(radius * 10) / 10;
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as unknown as { target: THREE.Vector3; update: () => void } | null;
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    const target = new THREE.Vector3(0, rounded / 2, 0);
    // distância para a esfera do modelo caber com folga (fov de 35°)
    const distance = (r / Math.sin(((35 / 2) * Math.PI) / 180)) * 1.45;
    const dir = new THREE.Vector3(0.62, 0.4, 0.68).normalize();
    camera.position.copy(target).addScaledVector(dir, distance);
    camera.lookAt(target);
    if (controls) {
      controls.target.copy(target);
      controls.update();
    }
    invalidate();
  }, [frameKey, camera, controls, rounded, r, invalidate]);
  return null;
}

export function Viewer(props: Props) {
  const colors = useThemeColors();
  const loaded = useModel(props.previewUrl, props.onState);
  const edges = useEdges(props.edgesUrl, props.mode === "wire");

  return (
    <Canvas
      frameloop="demand"
      dpr={[1, 2]}
      camera={{ position: [3.1, 2.6, 3.6], fov: 35, near: 0.01, far: 200 }}
      gl={{ antialias: true, alpha: true }}
      aria-label="Visualizador 3D: arraste para girar, role para aproximar"
    >
      <hemisphereLight args={["#ffffff", colors.cell, 1.15]} />
      <directionalLight position={[4, 7, 3]} intensity={1.7} />
      <directionalLight position={[-4, 3, -3]} intensity={0.55} />
      <Grid
        infiniteGrid
        cellSize={0.1}
        sectionSize={0.5}
        cellThickness={0.6}
        sectionThickness={1.1}
        cellColor={colors.cell}
        sectionColor={colors.section}
        fadeDistance={14}
        fadeStrength={1.6}
        followCamera={false}
      />
      {loaded && (
        <>
          <Model loaded={loaded} edges={edges} mode={props.mode} meshType={props.meshType} colors={colors} />
          <ContactShadows key={props.previewUrl ?? "vazio"} position={[0, 0.001, 0]} scale={5} blur={2.4} far={2.5} opacity={0.35} frames={1} color={colors.ink} />
        </>
      )}
      <OrbitControls makeDefault enableDamping dampingFactor={0.12} minDistance={0.6} maxDistance={20} maxPolarAngle={Math.PI * 0.495} />
      <Framer frameKey={props.frameKey} height={loaded?.height ?? 1} radius={loaded?.radius ?? 1.5} />
    </Canvas>
  );
}
