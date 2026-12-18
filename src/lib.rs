// MIT License
//
// Copyright (c) 2020-present Dmitry Stepanov and contributors.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Head-Related Transfer Function (HRTF) renderer.
//!
//! # Overview
//!
//! HRTF stands for [Head-Related Transfer Function](https://en.wikipedia.org/wiki/Head-related_transfer_function)
//! and can work only with spatial sounds. For each of such sound source after it was processed by HRTF you can
//! definitely tell from which location sound came from. In other words HRTF improves perception of sound to
//! the level of real life.
//!
//! # HRIR Spheres
//!
//! This crate uses Head-Related Impulse Response (HRIR) spheres to create HRTF spheres. HRTF sphere is a set of
//! points in 3D space which are connected into a mesh forming triangulated sphere. Each point contains spectrum
//! for left and right ears which will be used to modify samples from each spatial sound source to create binaural
//! sound. HRIR spheres can be found [here](https://github.com/mrDIMAS/hrir_sphere_builder/tree/master/hrtf_base/IRCAM).
//! HRIR spheres from the base are recorded in 44100 Hz sample rate, this crate performs **automatic** resampling to your
//! sample rate.
//!
//! # Performance
//!
//! HRTF is **heavy**, this is essential because HRTF requires some heavy math (fast Fourier transform, convolution,
//! etc.) and lots of memory copying.
//!
//! # Algorithm
//!
//! This crate uses overlap-save convolution to perform operations in frequency domain. Check
//! [this link](https://en.wikipedia.org/wiki/Overlap%E2%80%93save_method) for more info. Convolution
//! is performed twice per an input signal block with different gain and sampling vectors and then
//! cross-fade is applied to remove distortions (clicks, pops, buzzing, etc.).

#![allow(clippy::len_without_is_empty)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::manual_range_contains)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

// Fast Fourier transform.
extern crate rustfft;

// File reading.
extern crate byteorder;

// Resampling.
extern crate rubato;

use byteorder::{LittleEndian, ReadBytesExt};
use rubato::audioadapter_buffers::direct::SequentialSlice;
use rubato::Resampler;
use rustfft::{num_complex::Complex, num_traits::Zero, Fft, FftPlanner};
use std::{
    fmt::{Debug, Formatter},
    fs::File,
    io::{BufReader, Error, Read},
    ops::{Add, Sub},
    path::{Path, PathBuf},
    sync::Arc,
};

/// Simple 3d vector.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Vec3 {
    /// X component.
    pub x: f32,
    /// Y component.
    pub y: f32,
    /// Z component.
    pub z: f32,
}

impl Vec3 {
    /// Initializes new vector.
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    fn cross(self, other: Self) -> Vec3 {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    fn normalize(self) -> Vec3 {
        let i = 1.0 / self.dot(self).sqrt();
        Vec3 {
            x: self.x * i,
            y: self.y * i,
            z: self.z * i,
        }
    }

    fn scale(self, k: f32) -> Self {
        Self {
            x: self.x * k,
            y: self.y * k,
            z: self.z * k,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

#[derive(Debug)]
struct BaryCoords {
    u: f32,
    v: f32,
    w: f32,
}

impl BaryCoords {
    fn inside(&self) -> bool {
        // The epsilons are required because sometimes due to inaccuracies when searching for
        // the hit face, the neighboring face can be returned for rays intersecting close
        // to the edge.
        (self.u >= -f32::EPSILON)
            && (self.v >= -f32::EPSILON)
            && (self.u + self.v <= 1.0 + f32::EPSILON)
    }
}

fn get_barycentric_coords(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> BaryCoords {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;

    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;

    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;

    BaryCoords { u, v, w }
}

fn ray_triangle_intersection(origin: Vec3, dir: Vec3, vertices: &[Vec3; 3]) -> Option<BaryCoords> {
    let ba = vertices[1] - vertices[0];
    let ca = vertices[2] - vertices[0];

    let normal = ba.cross(ca).normalize();
    let d = -vertices[0].dot(normal);

    let u = -(origin.dot(normal) + d);
    let v = dir.dot(normal);
    let t = u / v;

    if t >= 0.0 && t <= 1.0 {
        let point = origin + dir.scale(t);
        let bary = get_barycentric_coords(point, vertices[0], vertices[1], vertices[2]);
        if bary.inside() {
            return Some(bary);
        }
    }
    None
}

/// All possible error that can occur during HRIR sphere loading.
#[derive(Debug)]
pub enum HrtfError {
    /// An io error has occurred (file does not exists, etc.)
    IoError(std::io::Error),

    /// It is not valid HRIR sphere file.
    InvalidFileFormat,

    /// HRIR has invalid length (zero).
    InvalidLength(usize),
}

impl From<std::io::Error> for HrtfError {
    fn from(io_err: Error) -> Self {
        HrtfError::IoError(io_err)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
struct Face {
    a: usize,
    b: usize,
    c: usize,
}

/// See module docs.
#[derive(Clone, Debug, PartialEq)]
pub struct HrtfSphere {
    length: usize,
    points: Vec<HrtfPoint>,
    face_bsp: FaceBsp,
    source: PathBuf,
}

fn make_hrtf(
    hrir: Vec<f32>,
    pad_length: usize,
    planner: &mut FftPlanner<f32>,
) -> Vec<Complex<f32>> {
    let mut hrir = hrir
        .into_iter()
        .map(|s| Complex::new(s, 0.0))
        .collect::<Vec<Complex<f32>>>();
    for _ in hrir.len()..pad_length {
        // Pad with zeros to length of context's output buffer.
        hrir.push(Complex::zero());
    }
    planner.plan_fft_forward(pad_length).process(hrir.as_mut());
    hrir
}

fn read_hrir(reader: &mut dyn Read, len: usize) -> Result<Vec<f32>, HrtfError> {
    let mut hrir = Vec::with_capacity(len);
    for _ in 0..len {
        hrir.push(reader.read_f32::<LittleEndian>()?);
    }
    Ok(hrir)
}

fn resample_hrir(hrir: Vec<f32>, resampler: &mut rubato::Async<f32>) -> Vec<f32> {
    resampler.reset();
    let input_len = hrir.len();
    let input = SequentialSlice::new(&hrir, 1, input_len).unwrap();
    let mut hrir = vec![0.0; resampler.process_all_needed_output_len(input_len)];
    let output_capacity = hrir.len();
    let mut output = SequentialSlice::new_mut(&mut hrir, 1, output_capacity).unwrap();
    let (_, output_len) = resampler
        .process_all_into_buffer(&input, &mut output, input_len, None)
        .unwrap();
    hrir.truncate(output_len);
    hrir
}

fn read_faces(reader: &mut dyn Read, index_count: usize) -> Result<Vec<Face>, HrtfError> {
    let mut indices = Vec::with_capacity(index_count);
    for _ in 0..index_count {
        indices.push(reader.read_u32::<LittleEndian>()?);
    }
    let faces = indices
        .chunks(3)
        .map(|f| Face {
            a: f[0] as usize,
            b: f[1] as usize,
            c: f[2] as usize,
        })
        .collect();
    Ok(faces)
}

/// Single point of HRIR sphere. See module docs for more info.
#[derive(Clone, Debug, PartialEq)]
pub struct HrirPoint {
    /// Position of point in cartesian coordinate space.
    pub pos: Vec3,
    left_hrir: Vec<f32>,
    right_hrir: Vec<f32>,
}

impl HrirPoint {
    /// Returns shared reference to spectrum for left ear.
    pub fn left_hrir(&self) -> &[f32] {
        &self.left_hrir
    }

    /// Returns shared reference to spectrum for right ear.
    pub fn right_hrir(&self) -> &[f32] {
        &self.right_hrir
    }
}

/// HRIR (Head-Related Impulse Response) spheres is a 3d mesh whose points contains impulse
/// responses for left and right ears. It is used for interpolation of impulse responses.
#[derive(Clone, Debug, PartialEq)]
pub struct HrirSphere {
    length: usize,
    points: Vec<HrirPoint>,
    faces: Vec<Face>,
    source: PathBuf,
}

impl HrirSphere {
    /// Tries to load a sphere from a file.
    pub fn from_file<P: AsRef<Path>>(path: P, device_sample_rate: u32) -> Result<Self, HrtfError> {
        let mut sphere = Self::new(
            BufReader::new(File::open(path.as_ref())?),
            device_sample_rate,
        )?;
        sphere.source = path.as_ref().to_owned();
        Ok(sphere)
    }

    /// Loads HRIR sphere from given source.
    ///
    /// # Coordinate system
    ///
    /// Hrtf spheres made in *right-handed* coordinate system. This fact can give weird positioning issues
    /// if your application uses *left-handed* coordinate system. However this can be fixed very easily:
    /// iterate over every point and invert X coordinate of it.
    ///
    /// # Sample rate
    ///
    /// HRIR spheres from [this](https://github.com/mrDIMAS/hrir_sphere_builder/tree/master/hrtf_base/IRCAM)
    /// base recorded in 44100 Hz sample rate. If your output device uses different sample rate, you have to
    /// resample initial set of .wav files and regenerate HRIR spheres. There could
    pub fn new<R: Read>(mut reader: R, device_sample_rate: u32) -> Result<Self, HrtfError> {
        let mut magic = [0; 4];
        reader.read_exact(&mut magic)?;
        if &magic != b"HRIR" {
            return Err(HrtfError::InvalidFileFormat);
        }

        let sample_rate = reader.read_u32::<LittleEndian>()?;
        let length = reader.read_u32::<LittleEndian>()? as usize;
        if length == 0 {
            return Err(HrtfError::InvalidLength(length));
        }
        let vertex_count = reader.read_u32::<LittleEndian>()? as usize;
        let index_count = reader.read_u32::<LittleEndian>()? as usize;

        let faces = read_faces(&mut reader, index_count)?;

        let ratio = device_sample_rate as f64 / sample_rate as f64;
        let params = rubato::SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: Some(0.95),
            oversampling_factor: 160,
            interpolation: rubato::SincInterpolationType::Cubic,
            window: rubato::WindowFunction::BlackmanHarris2,
        };
        let mut resampler = rubato::Async::<f32>::new_sinc(
            ratio,
            1.0,
            &params,
            length,
            1,
            rubato::FixedAsync::Input,
        )
        .unwrap();
        let mut points = Vec::with_capacity(vertex_count);
        let mut resampled_length = None;
        for _ in 0..vertex_count {
            let x = reader.read_f32::<LittleEndian>()?;
            let y = reader.read_f32::<LittleEndian>()?;
            let z = reader.read_f32::<LittleEndian>()?;

            let left_hrir = read_hrir(&mut reader, length)?;
            let right_hrir = read_hrir(&mut reader, length)?;

            let left_hrir = resample_hrir(left_hrir, &mut resampler);
            let right_hrir = resample_hrir(right_hrir, &mut resampler);
            let point_length = left_hrir.len();
            if point_length == 0 || right_hrir.len() != point_length {
                return Err(HrtfError::InvalidLength(point_length));
            }
            match resampled_length {
                None => resampled_length = Some(point_length),
                Some(expected_length) if expected_length != point_length => {
                    // Convolution assumes every HRIR in the sphere has the same length.
                    return Err(HrtfError::InvalidLength(point_length));
                }
                Some(_) => {}
            }

            points.push(HrirPoint {
                pos: Vec3 { x, y, z },
                left_hrir,
                right_hrir,
            });
        }

        Ok(Self {
            points,
            length: resampled_length.unwrap_or(length),
            faces,
            source: Default::default(),
        })
    }

    /// Applies specified transform to each point in sphere. Can be used to rotate or scale sphere.
    /// Transform shouldn't have translation part, otherwise result of bilinear sampling is undefined.
    pub fn transform(&mut self, matrix: &[f32; 16]) {
        for pt in self.points.iter_mut() {
            let x = pt.pos.x * matrix[0] + pt.pos.y * matrix[4] + pt.pos.z * matrix[8] + matrix[12];
            let y = pt.pos.x * matrix[1] + pt.pos.y * matrix[5] + pt.pos.z * matrix[9] + matrix[13];
            let z =
                pt.pos.x * matrix[2] + pt.pos.y * matrix[6] + pt.pos.z * matrix[10] + matrix[14];

            pt.pos.x = x;
            pt.pos.y = y;
            pt.pos.z = z;
        }
    }

    /// Returns shared reference to sphere points array.
    pub fn points(&self) -> &[HrirPoint] {
        &self.points
    }

    /// Returns mutable reference to sphere points array.
    pub fn points_mut(&mut self) -> &mut [HrirPoint] {
        &mut self.points
    }

    /// Returns length of impulse response. It is same across all points in the sphere.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Returns source file name (if any).
    pub fn source(&self) -> &Path {
        &self.source
    }
}

// FaceBsp is a data structure for quickly finding the face of the convex hull which the ray
// starting from point (0, 0, 0) inside of the hull hits. The space is partitioned by planes
// passing through edges of each face of the hull and (0, 0, 0). The resulting tree is stored
// as an array.
#[derive(Clone, Debug, PartialEq)]
struct FaceBsp {
    nodes: Vec<FaceBspNode>,
}

#[derive(Clone, Debug, PartialEq)]
enum FaceBspNode {
    // All planes pass through (0, 0, 0), so only normal is required. left_idx and right_idx
    // are indices into nodes, vec is in the left subspace if normal.dot(vec) > 0
    Split {
        normal: Vec3,
        left_idx: u32,
        right_idx: u32,
    },
    Leaf {
        face: Option<Face>,
    },
}

impl FaceBsp {
    fn new(vertices: &[Vec3], faces: &[Face]) -> Self {
        let edges = Self::edges_for_faces(faces);

        let mut nodes = vec![];
        Self::build(&mut nodes, &edges, faces, vertices);
        Self { nodes }
    }

    fn build(
        nodes: &mut Vec<FaceBspNode>,
        mut edges: &[(usize, usize)],
        faces: &[Face],
        vertices: &[Vec3],
    ) {
        // All vertices are in [-1.0, 1.0] range, so use the appropriate epsilon.
        const EPS: f32 = f32::EPSILON * 4.0;
        loop {
            let split_by = edges[0];
            edges = &edges[1..];
            // The plane passes through by split_by and (0, 0, 0).
            let normal = vertices[split_by.0].cross(vertices[split_by.1]);

            // Split faces into subspaces.
            let mut left_faces = vec![];
            let mut right_faces = vec![];
            for face in faces.iter().copied() {
                if normal.dot(vertices[face.a]) > EPS
                    || normal.dot(vertices[face.b]) > EPS
                    || normal.dot(vertices[face.c]) > EPS
                {
                    left_faces.push(face);
                }
                if normal.dot(vertices[face.a]) < -EPS
                    || normal.dot(vertices[face.b]) < -EPS
                    || normal.dot(vertices[face.c]) < -EPS
                {
                    right_faces.push(face);
                }
            }
            if left_faces.is_empty()
                || left_faces.len() == faces.len()
                || right_faces.is_empty()
                || right_faces.len() == faces.len()
            {
                // No reason to add a split, continue to the next edge.
                assert!(
                    !edges.is_empty(),
                    "No more remaining edges,\nnodes: {:?},\nfaces: {:?}",
                    nodes,
                    faces
                );
                continue;
            }
            // We need to process only edges from left faces in left subspace.
            let left_edges = Self::edges_for_faces(&left_faces);
            let right_edges = Self::edges_for_faces(&right_faces);

            // Left node is always the next one, leave the right one for now.
            let cur_idx = nodes.len();
            let left_idx = (nodes.len() + 1) as u32;
            nodes.push(FaceBspNode::Split {
                normal,
                left_idx,
                right_idx: 0,
            });
            // Process left subspace.
            Self::build_child(nodes, &left_edges, &left_faces, vertices);
            // Process right subspace and fill in the right node index.
            let next_idx = nodes.len() as u32;
            if let FaceBspNode::Split {
                ref mut right_idx, ..
            } = nodes[cur_idx]
            {
                *right_idx = next_idx;
            }
            Self::build_child(nodes, &right_edges, &right_faces, vertices);
            break;
        }
    }

    fn edges_for_faces(faces: &[Face]) -> Vec<(usize, usize)> {
        let mut edges: Vec<_> = faces
            .iter()
            .flat_map(|face| {
                [
                    (face.a.min(face.b), face.a.max(face.b)),
                    (face.a.min(face.c), face.a.max(face.c)),
                    (face.b.min(face.c), face.b.max(face.c)),
                ]
            })
            .collect();
        edges.sort_unstable();
        edges.dedup();
        // We always sort edges and then choose the first one for splitting, but randomly choosing
        // the splitting plane is more optimal. Here is the simplest LCG random generator. The
        // parameters were copied from Numerical Recipes.
        let first_idx =
            ((edges.len() as u32).overflowing_mul(1664525).0 + 1013904223) % edges.len() as u32;
        edges.swap(0, first_idx as usize);
        edges
    }

    fn build_child(
        nodes: &mut Vec<FaceBspNode>,
        edges: &[(usize, usize)],
        faces: &[Face],
        vertices: &[Vec3],
    ) {
        // We should have at most one remaining face if there are no remaining edges. This is not
        // true either due to a bug, or when the source data is incorrect (either the sphere is not
        // convex or the (0, 0, 0) is not inside the sphere).
        if faces.is_empty() {
            nodes.push(FaceBspNode::Leaf { face: None })
        } else if faces.len() == 1 {
            nodes.push(FaceBspNode::Leaf {
                face: Some(faces[0]),
            })
        } else {
            assert!(
                !edges.is_empty(),
                "No more remaining edges,\nnodes: {:?},\nfaces: {:?}",
                nodes,
                faces
            );
            Self::build(nodes, edges, faces, vertices);
        }
    }

    fn query(&self, dir: Vec3) -> Option<Face> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut idx = 0;
        loop {
            match self.nodes[idx] {
                FaceBspNode::Split {
                    normal,
                    left_idx,
                    right_idx,
                } => {
                    if normal.dot(dir) > 0.0 {
                        idx = left_idx as usize;
                    } else {
                        idx = right_idx as usize;
                    }
                }
                FaceBspNode::Leaf { face } => {
                    return face;
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct HrtfPoint {
    pos: Vec3,
    left_hrtf: Vec<Complex<f32>>,
    right_hrtf: Vec<Complex<f32>>,
}

impl HrtfSphere {
    fn new(hrir_sphere: HrirSphere, block_len: usize) -> Self {
        let mut planner = FftPlanner::new();
        let pad_length = pad_len(hrir_sphere.length, block_len);

        let vertices: Vec<_> = hrir_sphere.points.iter().map(|p| p.pos).collect();
        let points = hrir_sphere
            .points
            .into_iter()
            .map(|p| {
                let left_hrtf = make_hrtf(p.left_hrir, pad_length, &mut planner);
                let right_hrtf = make_hrtf(p.right_hrir, pad_length, &mut planner);

                HrtfPoint {
                    pos: p.pos,
                    left_hrtf,
                    right_hrtf,
                }
            })
            .collect();
        let face_bsp = FaceBsp::new(&vertices, &hrir_sphere.faces);

        Self {
            points,
            length: hrir_sphere.length,
            face_bsp,
            source: hrir_sphere.source,
        }
    }

    /// Returns a path to resource from which HrtfSphere was created.
    pub fn source(&self) -> &Path {
        &self.source
    }

    /// Sampling with bilinear interpolation. See more info here <http://www02.smt.ufrj.br/~diniz/conf/confi117.pdf>
    pub fn sample_bilinear(
        &self,
        left_hrtf: &mut Vec<Complex<f32>>,
        right_hrtf: &mut Vec<Complex<f32>>,
        dir: Vec3,
    ) {
        let dir = dir.scale(10.0);
        let face = self.face_bsp.query(dir).unwrap();
        let a = self.points.get(face.a).unwrap();
        let b = self.points.get(face.b).unwrap();
        let c = self.points.get(face.c).unwrap();
        if let Some(bary) =
            ray_triangle_intersection(Vec3::new(0.0, 0.0, 0.0), dir, &[a.pos, b.pos, c.pos])
        {
            let len = a.left_hrtf.len();

            left_hrtf.resize(len, Complex::zero());
            for (((t, u), v), w) in left_hrtf
                .iter_mut()
                .zip(a.left_hrtf.iter())
                .zip(b.left_hrtf.iter())
                .zip(c.left_hrtf.iter())
            {
                *t = *u * bary.u + *v * bary.v + *w * bary.w;
            }

            right_hrtf.resize(len, Complex::zero());
            for (((t, u), v), w) in right_hrtf
                .iter_mut()
                .zip(a.right_hrtf.iter())
                .zip(b.right_hrtf.iter())
                .zip(c.right_hrtf.iter())
            {
                *t = *u * bary.u + *v * bary.v + *w * bary.w;
            }
        }
    }
}

#[inline]
fn pad_len(hrtf_len: usize, block_len: usize) -> usize {
    // Total length for each temporary buffer.
    // The value defined by overlap-save convolution method:
    //
    // pad_length = M + N - 1,
    //
    // where M - signal length, N - hrtf length
    block_len + hrtf_len - 1
}

/// See module docs.
pub struct HrtfProcessor {
    hrtf_sphere: HrtfSphere,
    left_buffer: Vec<Complex<f32>>,
    right_buffer: Vec<Complex<f32>>,
    scratch_buffer: Vec<Complex<f32>>,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    left_hrtf: Vec<Complex<f32>>,
    right_hrtf: Vec<Complex<f32>>,
    source_len: usize,
    crossfade_buffers: [Vec<(f32, f32)>; 2],
}

impl Debug for HrtfProcessor {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "HrtfProcessor")
    }
}

impl Clone for HrtfProcessor {
    fn clone(&self) -> Self {
        Self {
            hrtf_sphere: self.hrtf_sphere.clone(),
            left_buffer: self.left_buffer.clone(),
            right_buffer: self.right_buffer.clone(),
            scratch_buffer: self.scratch_buffer.clone(),
            fft: self.fft.clone(),
            ifft: self.ifft.clone(),
            left_hrtf: self.left_hrtf.clone(),
            right_hrtf: self.right_hrtf.clone(),
            source_len: self.source_len,
            crossfade_buffers: self.crossfade_buffers.clone(),
        }
    }
}

impl PartialEq for HrtfProcessor {
    fn eq(&self, other: &Self) -> bool {
        self.hrtf_sphere == other.hrtf_sphere
            && self.left_buffer == other.left_buffer
            && self.right_buffer == other.right_buffer
            && self.scratch_buffer == other.scratch_buffer
            && self.left_hrtf == other.left_hrtf
            && self.right_hrtf == other.right_hrtf
            && self.source_len == other.source_len
            && self.crossfade_buffers == other.crossfade_buffers
    }
}

/// Provides unified way of extracting single channel (left) from any set of interleaved samples
/// (LLLLL..., LRLRLRLR..., etc).
pub trait InterleavedSamples {
    /// Returns first sample from set of interleaved samples.
    fn left(&self) -> f32;
}

impl InterleavedSamples for f32 {
    fn left(&self) -> f32 {
        *self
    }
}

impl InterleavedSamples for (f32, f32) {
    fn left(&self) -> f32 {
        self.0
    }
}

/// Contains all input parameters for HRTF signal processing.
pub struct HrtfContext<'a, 'b, 'c, T: InterleavedSamples> {
    /// Source of interleaved samples to be processed. HRTF works **only** with mono sources, so source
    /// must implement InterleavedSamples trait which must provide sample from left channel only.
    /// Source must have `source_len` length (the same length as the one passed to [`HrtfProcessor::new`]),
    /// Otherwise [`HrtfProcessor::process_samples`] will panic!
    pub source: &'a [T],
    /// An output buffer to write processed samples to. It must be **stereo** buffer, processed samples
    /// will be mixed with samples in output buffer.
    pub output: &'b mut [(f32, f32)],
    /// New sampling vector. It must be a vector from a sound source position to a listener. If your
    /// listener has orientation, then you should transform this vector into a listener space first.
    pub new_sample_vector: Vec3,
    /// Sampling vector from previous frame.
    pub prev_sample_vector: Vec3,
    /// New gain for given slice. It is used to interpolate gain so output signal will have
    /// smooth transition from frame to frame. It is very important for click-free processing.
    pub new_gain: f32,
    /// Gain from previous frame. It is used to interpolate gain so output signal will have
    /// smooth transition from frame to frame. It is very important for click-free processing.
    pub prev_gain: f32,
    /// Temporary buffer used for continuous convolution. It must point to unique buffer which
    /// associated with a single sound source.
    pub history: &'c mut Vec<f32>,
}

impl HrtfProcessor {
    /// Creates new HRTF processor using specified HRTF sphere.
    ///
    /// # Args
    ///
    /// `source_len` - length of the input data that will be processed on each [`Self::process_samples`]
    /// call. It must match with the length of `source` in [`HrtfContext`].
    ///
    /// # Performance
    ///
    /// For maximum performance `source_len` should be 2^N + 1 (513, 1025, 2049, etc.). This length
    /// significantly improves performance (~3.5 times) of fast Fourier transform (FFT), that is used
    /// a lot in the processor.
    pub fn new(hrir_sphere: HrirSphere, source_len: usize) -> Self {
        assert_ne!(source_len, 0);

        let hrtf_sphere = HrtfSphere::new(hrir_sphere, source_len);

        let pad_length = pad_len(hrtf_sphere.length, source_len);

        // Acquire default HRTFs for left and right channels.
        let pt = hrtf_sphere.points.first().unwrap();
        let left_hrtf = pt.left_hrtf.clone();
        let right_hrtf = pt.right_hrtf.clone();

        let mut planner = FftPlanner::new();

        let fft = planner.plan_fft_forward(pad_length);
        let ifft = planner.plan_fft_inverse(pad_length);
        let scratch_len = fft
            .get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len());

        Self {
            hrtf_sphere,
            left_buffer: vec![Complex::zero(); pad_length],
            right_buffer: vec![Complex::zero(); pad_length],
            scratch_buffer: vec![Complex::zero(); scratch_len],
            crossfade_buffers: [vec![(0.0, 0.0); source_len], vec![(0.0, 0.0); source_len]],
            fft,
            ifft,
            left_hrtf,
            right_hrtf,
            source_len,
        }
    }

    /// Returns shared reference to current hrtf sphere.
    pub fn hrtf_sphere(&self) -> &HrtfSphere {
        &self.hrtf_sphere
    }

    // Overlap-save convolution. See more info here:
    // https://en.wikipedia.org/wiki/Overlap%E2%80%93save_method
    //
    // # Notes
    //
    // It is much faster than direct convolution (in case for long impulse responses and signals).
    // Check table here: https://ccrma.stanford.edu/~jos/ReviewFourier/FFT_Convolution_vs_Direct.html
    //
    // I measured performance and direct convolution was 8-10 times slower than overlap-save
    // convolution with impulse response length of 512 and signal length of 3545 samples.
    fn process_block_overlap_save<T>(
        &mut self,
        in_buffer: &[T],
        history: &mut [f32],
        out_buffer: &mut [(f32, f32)],
        k: f32,
    ) where
        T: InterleavedSamples,
    {
        fn mul_complex(signal: &mut [Complex<f32>], hrtf: &[Complex<f32>]) {
            for (signal_sample, hrtf_sample) in signal.iter_mut().zip(hrtf) {
                *signal_sample *= *hrtf_sample;
            }
        }

        let hrtf_len = self.hrtf_sphere.length - 1;

        // Copy overlapping section in the beginning of the buffer.
        assert!(self.left_buffer.len() > hrtf_len);
        assert_eq!(history.len(), hrtf_len);
        #[allow(clippy::needless_range_loop)]
        for i in 0..hrtf_len {
            self.left_buffer[i] = Complex::new(history[i], 0.0);
        }

        // Fill the rest of the buffer with samples that needs to be processed.
        for (a, b) in self.left_buffer[hrtf_len..].iter_mut().zip(in_buffer) {
            *a = Complex::new(b.left(), 0.0);
        }

        // Clone the last N overlapping samples back to history buffer for next iteration.
        let end_portion = &self.left_buffer[self.left_buffer.len() - hrtf_len..];
        assert_eq!(end_portion.len(), hrtf_len);
        for i in 0..hrtf_len {
            history[i] = end_portion[i].re;
        }

        // Transform the samples into the frequency domain.
        self.fft
            .process_with_scratch(&mut self.left_buffer, &mut self.scratch_buffer);

        // Right channel has exactly the same data, but will be processed with different transfer
        // function.
        self.right_buffer.copy_from_slice(&self.left_buffer);

        // Multiply channels with transfer function of each ear.
        mul_complex(&mut self.left_buffer, &self.left_hrtf);
        self.ifft
            .process_with_scratch(&mut self.left_buffer, &mut self.scratch_buffer);

        mul_complex(&mut self.right_buffer, &self.right_hrtf);
        self.ifft
            .process_with_scratch(&mut self.right_buffer, &mut self.scratch_buffer);

        // Extract and rescale useful portion of processed data in the dest buffer.
        let left_payload = &self.left_buffer[hrtf_len..];
        let right_payload = &self.right_buffer[hrtf_len..];
        assert_eq!(left_payload.len(), right_payload.len());
        assert_eq!(left_payload.len(), self.source_len);
        for i in 0..self.source_len {
            let (dest_left, dest_right) = &mut out_buffer[i];
            *dest_left = left_payload[i].re * k;
            *dest_right = right_payload[i].re * k;
        }
    }

    fn crossfade_and_mix(&self, output: &mut [(f32, f32)]) {
        let prev = self.crossfade_buffers[0].as_slice();
        let current = self.crossfade_buffers[1].as_slice();
        assert_eq!(prev.len(), current.len());
        assert_eq!(prev.len(), self.source_len);
        let mut t = 0.0;
        let dt = 1.0 / self.source_len.saturating_sub(1) as f32;
        for i in 0..self.source_len {
            let (out_left, out_right) = &mut output[i];
            let (prev_left, prev_right) = prev[i];
            let (curr_left, curr_right) = current[i];

            let inv_t = 1.0 - t;

            *out_left += inv_t * prev_left + t * curr_left;
            *out_right += inv_t * prev_right + t * curr_right;

            t += dt;
        }
    }

    /// Processes given input samples and sums processed signal with output buffer. This method designed
    /// to be used in a loop, it requires some info from previous frame. Check `HrtfContext` for more info.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use hrtf::{HrirSphere, HrtfContext, HrtfProcessor, Vec3};
    /// let hrir_sphere = HrirSphere::from_file("your_file", 44100).unwrap();
    ///
    /// let mut processor = HrtfProcessor::new(hrir_sphere, 1024);
    ///
    /// let source = vec![0.; 1024]; // Fill with something useful.
    /// let mut output = vec![(0.0, 0.0); 1024];
    /// let mut history = vec![];
    ///
    /// let context = HrtfContext {
    ///     source: &source,
    ///     output: &mut output,
    ///     new_sample_vector: Vec3{x: 0.0, y: 0.0, z: 1.0},
    ///     prev_sample_vector: Vec3{x: 0.0, y: 0.0, z: 1.0},
    ///     history: &mut history,
    ///     // For simplicity, keep gain at 1.0 so there will be no interpolation.
    ///     new_gain: 1.0,
    ///     prev_gain: 1.0,
    /// };
    ///
    /// processor.process_samples(context);
    /// ```
    pub fn process_samples<T: InterleavedSamples>(&mut self, context: HrtfContext<T>) {
        let HrtfContext {
            source,
            output,
            new_sample_vector,
            prev_sample_vector,
            history,
            prev_gain,
            new_gain,
        } = context;

        let hrtf_len = self.hrtf_sphere.length - 1;

        if history.len() != 2 * hrtf_len {
            *history = vec![0.0; 2 * hrtf_len];
        }
        let (prev_history, history) = history.split_at_mut(hrtf_len);
        assert_eq!(prev_history.len(), history.len());

        assert_eq!(self.source_len, source.len());
        assert!(output.len() >= self.source_len);

        let mut crossfade_buffers = std::mem::take(&mut self.crossfade_buffers);
        for (sampling_vector, gain, buffer_idx, history) in [
            (prev_sample_vector, prev_gain, 0, prev_history),
            (new_sample_vector, new_gain, 1, history),
        ] {
            self.hrtf_sphere.sample_bilinear(
                &mut self.left_hrtf,
                &mut self.right_hrtf,
                sampling_vector,
            );
            let k = gain / (pad_len(self.hrtf_sphere.length, self.source_len) as f32);
            let dest = &mut crossfade_buffers[buffer_idx];
            self.process_block_overlap_save(source, history, dest, k);
        }
        self.crossfade_buffers = crossfade_buffers;

        self.crossfade_and_mix(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_f32(bytes: &mut Vec<u8>, value: f32) {
        bytes.extend(value.to_le_bytes());
    }

    fn test_hrir_sphere(sample_rate: u32, hrir_len: usize) -> Vec<u8> {
        test_hrir_sphere_with_impulse(sample_rate, hrir_len, 0)
    }

    fn test_hrir_sphere_with_impulse(
        sample_rate: u32,
        hrir_len: usize,
        impulse_index: usize,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(b"HRIR");
        push_u32(&mut bytes, sample_rate);
        push_u32(&mut bytes, hrir_len as u32);
        push_u32(&mut bytes, 1);
        push_u32(&mut bytes, 0);

        push_f32(&mut bytes, 0.0);
        push_f32(&mut bytes, 0.0);
        push_f32(&mut bytes, 1.0);

        for i in 0..hrir_len {
            push_f32(&mut bytes, if i == impulse_index { 1.0 } else { 0.0 });
        }
        for i in 0..hrir_len {
            push_f32(&mut bytes, if i == impulse_index { 1.0 } else { 0.0 });
        }

        bytes
    }

    fn tetrahedron_hrir_sphere(hrir_len: usize) -> HrirSphere {
        let points = [
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
        ]
        .iter()
        .copied()
        .map(|pos| HrirPoint {
            pos,
            left_hrir: vec![0.0; hrir_len],
            right_hrir: vec![0.0; hrir_len],
        })
        .collect();

        HrirSphere {
            length: hrir_len,
            points,
            faces: vec![
                Face { a: 0, b: 1, c: 2 },
                Face { a: 0, b: 3, c: 1 },
                Face { a: 0, b: 2, c: 3 },
                Face { a: 1, b: 3, c: 2 },
            ],
            source: Default::default(),
        }
    }

    fn tetrahedron_hrir_sphere_bytes(
        sample_rate: u32,
        hrir_len: usize,
        impulse_index: usize,
    ) -> Vec<u8> {
        tetrahedron_hrir_sphere_bytes_with(sample_rate, hrir_len, |i| {
            if i == impulse_index {
                1.0
            } else {
                0.0
            }
        })
    }

    fn tetrahedron_hrir_sphere_bytes_with<F>(
        sample_rate: u32,
        hrir_len: usize,
        mut hrir: F,
    ) -> Vec<u8>
    where
        F: FnMut(usize) -> f32,
    {
        let mut bytes = Vec::new();
        bytes.extend(b"HRIR");
        push_u32(&mut bytes, sample_rate);
        push_u32(&mut bytes, hrir_len as u32);
        push_u32(&mut bytes, 4);
        push_u32(&mut bytes, 12);

        for index in [0_u32, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2] {
            push_u32(&mut bytes, index);
        }

        for pos in [
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
        ] {
            push_f32(&mut bytes, pos.x);
            push_f32(&mut bytes, pos.y);
            push_f32(&mut bytes, pos.z);

            for i in 0..hrir_len {
                push_f32(&mut bytes, hrir(i));
            }
            for i in 0..hrir_len {
                push_f32(&mut bytes, hrir(i));
            }
        }

        bytes
    }

    fn broadband_hrir_sample(i: usize) -> f32 {
        let t = i as f32;
        let decay = (-t / 96.0).exp();
        decay
            * ((0.17 * t).sin() * 0.45
                + (0.47 * t).sin() * 0.28
                + (1.73 * t).sin() * 0.18
                + if i == 0 { 1.0 } else { 0.0 })
    }

    fn processor_rms(device_sample_rate: u32, impulse_index: usize) -> f32 {
        let bytes = tetrahedron_hrir_sphere_bytes(44_100, 512, impulse_index);
        let hrir_sphere = HrirSphere::new(&bytes[..], device_sample_rate).unwrap();
        let mut processor = HrtfProcessor::new(hrir_sphere, 1024);
        let mut history = vec![];
        let mut seed = 0x1234_5678_u32;
        let source = (0..1024)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect::<Vec<_>>();

        let mut sum = 0.0;
        let mut count = 0_usize;
        for _ in 0..128 {
            let mut output = vec![(0.0, 0.0); 1024];
            processor.process_samples(HrtfContext {
                source: &source,
                output: &mut output,
                new_sample_vector: Vec3::new(0.0, 0.0, 1.0),
                prev_sample_vector: Vec3::new(0.0, 0.0, 1.0),
                history: &mut history,
                new_gain: 1.0,
                prev_gain: 1.0,
            });
            for (left, right) in output {
                sum += left * left + right * right;
                count += 2;
            }
        }

        (sum / count as f32).sqrt()
    }

    #[test]
    fn resampling_updates_reported_hrir_length() {
        let bytes = test_hrir_sphere(44_100, 512);

        let original = HrirSphere::new(&bytes[..], 44_100).unwrap();
        let upsampled = HrirSphere::new(&bytes[..], 96_000).unwrap();
        let downsampled = HrirSphere::new(&bytes[..], 27_000).unwrap();

        assert_eq!(original.len(), 512);
        assert_eq!(original.points()[0].left_hrir().len(), original.len());

        assert!(upsampled.len() > original.len());
        assert_eq!(upsampled.points()[0].left_hrir().len(), upsampled.len());
        assert_eq!(upsampled.points()[0].right_hrir().len(), upsampled.len());

        assert!(downsampled.len() < original.len());
        assert_eq!(downsampled.points()[0].left_hrir().len(), downsampled.len());
        assert_eq!(
            downsampled.points()[0].right_hrir().len(),
            downsampled.len()
        );
    }

    #[test]
    fn processor_allocates_enough_fft_scratch() {
        let processor = HrtfProcessor::new(tetrahedron_hrir_sphere(1664), 128);

        assert!(processor.scratch_buffer.len() >= processor.fft.get_inplace_scratch_len());
        assert!(processor.scratch_buffer.len() >= processor.ifft.get_inplace_scratch_len());
    }

    #[test]
    fn near_identity_resampling_does_not_drop_delayed_hrir_tail() {
        let exact = processor_rms(44_100, 0);
        let near = processor_rms(44_101, 0);

        assert!(near > exact * 0.9);

        for impulse_index in [0, 1, 32, 128, 256, 511] {
            let bytes = tetrahedron_hrir_sphere_bytes(44_100, 512, impulse_index);
            let exact_sphere = HrirSphere::new(&bytes[..], 44_100).unwrap();
            let near_sphere = HrirSphere::new(&bytes[..], 44_101).unwrap();
            assert!(near_sphere.points()[0].left_hrir().len() >= exact_sphere.len());
        }
    }

    #[test]
    fn exact_sample_rate_uses_same_filter_path_as_near_identity() {
        let bytes = tetrahedron_hrir_sphere_bytes_with(44_100, 512, broadband_hrir_sample);
        let exact = HrirSphere::new(&bytes[..], 44_100).unwrap();
        let near = HrirSphere::new(&bytes[..], 44_101).unwrap();

        let exact_sum = exact.points()[0].left_hrir().iter().sum::<f32>();
        let near_sum = near.points()[0].left_hrir().iter().sum::<f32>();

        assert!((exact_sum - near_sum).abs() < 0.02);
    }
    #[test]
    fn rejects_invalid_and_partial_magic_headers() {
        for bad_magic in [b"HTML", b"xRxx", b"xxIx", b"xxxR", b"XXXX"] {
            let mut bytes = test_hrir_sphere(44_100, 64);
            bytes[..4].copy_from_slice(bad_magic);
            assert!(
                matches!(
                    HrirSphere::new(&bytes[..], 44_100),
                    Err(HrtfError::InvalidFileFormat)
                ),
                "expected InvalidFileFormat for magic {:?}",
                bad_magic
            );
        }
    }
}
