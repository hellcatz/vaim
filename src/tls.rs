// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! TLS for the pool connection and for a config URL.
//!
//! The pool connector accepts any certificate. A config URL uses the system
//! certificate store. Handshake signatures are still checked.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{self, CryptoProvider};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, RootCertStore, SignatureScheme,
    StreamOwned,
};

use crate::error::{Error, ErrorKind};

fn tls_err(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Network, message)
}

// The pool stack is ring. aws-lc-rs is not a dependency. rustls 0.23.48 marks
// this provider deprecated because it has no post-quantum key exchange.
#[allow(deprecated)]
fn tls_provider() -> Arc<CryptoProvider> {
    Arc::new(crypto::ring::default_provider())
}

/// Accepts any certificate and hostname. Handshake signatures are still checked.
#[derive(Debug)]
struct AcceptAnyServerCerts {
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for AcceptAnyServerCerts {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

pub(crate) fn verified_tls_config() -> Result<Arc<ClientConfig>, Error> {
    let loaded = rustls_native_certs::load_native_certs();
    if loaded.certs.is_empty() {
        let detail = match loaded.errors.first() {
            Some(err) => err.to_string(),
            None => "the system store has no certificates".to_string(),
        };
        return Err(tls_err(detail));
    }
    let mut roots = RootCertStore::empty();
    roots.add_parsable_certificates(loaded.certs);
    if roots.roots.is_empty() {
        return Err(tls_err("the system store has no usable certificates"));
    }
    let config = ClientConfig::builder_with_provider(tls_provider())
        .with_protocol_versions(rustls::DEFAULT_VERSIONS)
        .map_err(|err| tls_err(err.to_string()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

pub(crate) fn pool_tls_config() -> Result<Arc<ClientConfig>, Error> {
    let provider = tls_provider();
    let verifier = Arc::new(AcceptAnyServerCerts {
        provider: Arc::clone(&provider),
    });
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(rustls::DEFAULT_VERSIONS)
        .map_err(|err| tls_err(err.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

pub(crate) fn tls_handshake<F>(
    config: Arc<ClientConfig>,
    host: &str,
    mut tcp: TcpStream,
    mut stop: F,
) -> Result<StreamOwned<ClientConnection, TcpStream>, Error>
where
    F: FnMut() -> bool,
{
    let name = ServerName::try_from(host)
        .map_err(|err| tls_err(err.to_string()))?
        .to_owned();
    let mut conn = ClientConnection::new(config, name).map_err(|err| tls_err(err.to_string()))?;
    while conn.is_handshaking() {
        if stop() {
            return Err(tls_err("stopped during TLS handshake"));
        }
        if let Err(err) = conn.complete_io(&mut tcp) {
            if stop() {
                return Err(tls_err("stopped during TLS handshake"));
            }
            return Err(tls_err(err.to_string()));
        }
    }
    Ok(StreamOwned::new(conn, tcp))
}

pub(crate) enum Io {
    Tcp(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for Io {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Io::Tcp(stream) => stream.read(buf),
            Io::Tls(stream) => stream.read(buf),
        }
    }
}

impl Write for Io {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Io::Tcp(stream) => stream.write(buf),
            Io::Tls(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Io::Tcp(stream) => stream.flush(),
            Io::Tls(stream) => stream.flush(),
        }
    }
}
