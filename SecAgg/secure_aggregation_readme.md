# 1. Overall purpose of the project

In federated learning, each client performs local training on its own data and produces an update. Normally, these updates are sent collectively to the server, and the server aggregates them. However, there is a privacy problem here: 

* if the server sees individual client updates,
* information about the client can leak from these updates.

For this reason, secure aggregation is used. What is done in this project is as follows:

* Each client masks its own update
* The server sees only the masked update
* At the end of the round, masks are properly removed
* The server only obtains the aggregate sum
* It cannot learn individual client updates

# 2. Where is the post-quantum part? 

In this prototype, the post-quantum transition is used in two main places:

**A. Digital signature**

To verify that the messages truly come from the correct client, a Dilithium / ML-DSA based signature wrapper is used instead of the classical Ed25519. This is used in the following messages:

* masked update messages
* self reveal messages
* recovery reveal messages

That is, the server checks:

* who the incoming message came from
* whether it was modified in transit.

**B. Shared secret establishment / KEM**

A Kyber / ML-KEM wrapper is used for client-client pairwise secret establishment and for transporting reveal shares to the server. This is important in two places:

**1. Client-client pairwise shared secret**

Two clients need a shared secret to be able to derive the same pairwise mask. In this project, Kyber-based KEM helpers are used to establish this secret.

**2. Reveal share transport**

The Shamir shares sent during the reveal phase do not go directly in plaintext. Instead:

* they are encapsulated into the receiver's KEM public key
* a shared secret is obtained
* a symmetric key is derived from that secret
* the share payload is encrypted with AEAD

In other words, the reveal transport layer works as:

* ML-KEM + AEAD.

# 3. Big picture of the protocol

There are two main actors in the system:

* Client
* Server

**Client's responsibilities**
* prepare its own update
* mask it
* generate necessary shares
* sign messages
* send reveal shares if needed

**Server's responsibilities**
* collect masked updates
* verify message signatures
* make survivor/dropped distinction at the end of the round
* collect and open reveal shares
* remove masks and obtain the final aggregate 

# 4. Core concepts

A few core concepts are important to understand this project.

**4.1 Self-mask**

Each client adds a random mask known only to itself to its update. 

The source of this mask is a self seed. At the end of the round, the server does not know this self seed directly. However, it can be reconstructed if enough shares (up to the threshold) are collected thanks to the Shamir shares previously distributed to other clients.

**4.2 Pairwise mask**

Each client generates pairwise masks derived from the shared secret with other clients. For example, client i and client j derive the same mask from the same secret. However, one uses this with a +m sign, and the other with a -m sign. This way, when two updates are summed, the pairwise masks cancel each other out.

The logic for this is determined by `secagg_mask_sign(i, j)`:

* if i < j → +1
* if i > j → -1 

**4.3 Recovery secret**

If a client drops, its pairwise mask contribution may not completely cancel out. In this case, a recovery secret is needed to gather the pairwise seed information of the dropped client. This recovery secret is also divided into shares using Shamir. At the end of the round, if the server collects enough recovery shares, it can extract the leftover pairwise masks of the dropped client.

**4.4 Threshold**

The system uses a fixed threshold (`SECAGG_THRESHOLD`). This is important for:

* the minimum number of shares for Shamir reconstruction
* the minimum number of survivors for secure aggregation to work without aborting

If it falls below the threshold, the round is aborted.

# 5. File structure and the role of each file

Below I explain the files in a more practical language.

**5.1 crypto_core.c / crypto_core.h**

This file contains common cryptographic helpers. 

Important functions here:

* **secagg_crypto_init()**: Performs libsodium initialization. It is called once at the beginning of the program.
* **secagg_kdf(...)**: Derives a seed from key material with the context of round id and label. This is specifically used in pairwise seed generation.
* **secagg_prg(...)**: Deterministically produces an array of float masks from a seed. This ensures that masks can be reproduced.
* **secagg_mask_sign(i, j)**: Determines the sign of the pairwise mask.
* **secagg_random_bytes(...)**: Generates random bytes.
* **secagg_secure_zero(...)**: Clears sensitive data from memory. 

This file does not directly manage the protocol flow; but it provides the core helpers that other modules rely on.

**5.2 masks.c / masks.h**

This file is the masking engine. 

The task here is:
* generating self mask
* generating pairwise mask
* applying these onto the update

* **masks_init(...)**: Initializes the mask state and generates the self seed.
* **masks_register_peer_secret(...)**: Derives a pairwise seed from the shared secret established with a peer.
* **masks_apply(...)**: Adds the following onto the update: self mask, pairwise mask with active peers.
* **masks_expand_self(...)**: Reproduces the self mask from the self seed.
* **masks_expand_pairwise(...)**: Reproduces the pairwise mask for a specific peer.

This file handles the "making the update invisible" part of secure aggregation.

**5.3 secret_sharing.c / secret_sharing.h**

This file implements Shamir Secret Sharing.

**Basic logic**
A secret is:
* divided into n shares
* reconstructed with at least t shares
* the secret cannot be extracted with fewer than t shares

**Important functions**
* **shamir_share_alloc(...)**: Allocates a share struct.
* **shamir_share_free(...)**: Cleans up and frees the share memory.
* **shamir_split(...)**: Splits the secret into shares.
* **shamir_reconstruct(...)**: Reconstructs the secret if there are enough shares.

This file is used in:
* self seed sharing
* recovery secret sharing 

**5.4 recovery.c / recovery.h**

This file carries the dropped client recovery logic.

**Logic**
The pairwise seeds of the dropped client are packed into a single flat buffer. This is called the recovery secret.

**Important functions**
* **recovery_pack(...)**: Writes the pairwise seed array into the recovery secret buffer.
* **recovery_unpack(...)**: Converts the recovery secret back into the seed array.
* **recovery_split(...)**: Splits the recovery secret into Shamir shares.
* **recovery_reconstruct(...)**: Reconstructs the recovery secret from recovery shares.

This file plays a critical role, especially for the server to extract the leftover mask contributions of dropped clients.

**5.5 messages.c / messages.h**

This file defines the canonical byte arrays to be signed.

A very important topic in cryptography is: "what data is being signed?" Raw memory representations of structs are not used. Instead, a controlled byte layout is created.

**Message types**
* `MSG_MASKED_UPDATE`
* `MSG_SELF_REVEAL`
* `MSG_RECOVERY_REVEAL`

**Important functions**
* **msg_masked_update_signable(...)**: Creates the signable byte array for the masked update.
* **msg_self_reveal_signable(...)**: Creates the signable byte array for the self reveal.
* **msg_recovery_reveal_signable(...)**: Creates the signable byte array for the recovery reveal.

In the new version, the signable fields in reveal messages also include:
* KEM ciphertext
* AEAD nonce
* AEAD ciphertext

So all critical parts of the reveal transport are under signature protection.

**5.6 transport.c / transport.h**

This file ensures message transport security.

It has two main tasks:

**A. Reveal share transport encryption**
While reveal shares go to the server:
* encapsulated into the receiver's ML-KEM public key
* shared secret is obtained
* AEAD key is derived from this secret
* share payload is encrypted with XChaCha20-Poly1305

Therefore, the transport encrypted share structure carries these fields: `kem_ciphertext`, `nonce`, `ciphertext`.

**B. Signature**
This file also:
* generates signatures with Dilithium
* verifies signatures with Dilithium

**Important functions**
* **transport_encrypt_share(...)**: Encrypts a `shamir_share_t` with KEM+AEAD.
* **transport_decrypt_share(...)**: Decrypts the encrypted share and reconstructs the share structure.
* **transport_encrypted_share_free(...)**: Cleans up encrypted share buffers.
* **transport_sign(...)**: Signs the message with Dilithium.
* **transport_verify(...)**: Verifies the signature.

This file is essentially the "wire security" layer.

**5.7 client_round.c / client_round.h**

This file is the client-side round manager. Meaning, it coordinates in what order the client will do things during the round.

**Client round lifecycle**
The header summarizes this lifecycle:
* `client_round_init()`
* peer public key registrations
* peer-KEM secret establishment
* `client_round_build_shares()`
* `client_round_mask_update()`
* `client_round_make_masked_msg()`
* reveal messages
* `client_round_destroy()`

**Important functions**
* **client_keygen_sign(...)**: Generates Dilithium signature keypair for the client.
* **client_keygen_box(...)**: Generates ML-KEM keypair for the client.
* **client_round_init(...)**: Initializes the client round state.
* **client_round_register_peer_keys(...)**: Registers the public keys of other clients.
* **client_round_make_peer_kem_ciphertext(...)**: Called by the lower-id client. Establishes a shared secret with the peer and generates KEM ciphertext.
* **client_round_accept_peer_kem_ciphertext(...)**: Called by the higher-id client. Decapsulates the incoming KEM ciphertext and obtains the same shared secret.

These two functions establish the client-client shared secret required for pairwise masking via the PQ path.

* **client_round_register_peer_secret(...)**: Still exists at the legacy level. But now the secret normalized by KEM helpers is mostly used here.
* **client_round_build_shares(...)**: Generates Shamir shares for self seed and recovery secret.
* **client_round_mask_update(...)**: Masks the update in-place.
* **client_round_make_masked_msg(...)**: Signs and prepares the masked update message.
* **client_round_make_self_reveal(...)**: Generates a self reveal message for a survivor client target.
* **client_round_make_recovery_reveal(...)**: Generates a recovery reveal message for a dropped client target.
* **client_round_destroy(...)**: Cleans up the client state.

In short, this file: sets up the client state, prepares pairwise secrets, generates shares, masks the update, prepares messages.

**5.8 server_round.c / server_round.h**

This file is the server-side round manager.

**Server's task:**
* collecting masked updates
* accepting reveal shares
* recovering the aggregate

**Important functions**
* **server_keygen_box(...)**: Generates ML-KEM keypair for the server. Necessary for decrypting reveal shares.
* **server_init(...)**: Initializes the server round state.
* **server_register_client_keys(...)**: Registers client public keys.
* **server_accept_masked_update(...)**: For the masked update message: verifies it, checks round id, adds to `masked_sum`.
* **server_finalize_round(...)**: Determines who sent updates: survivor, dropped.
* **server_accept_self_reveal(...)**: Verifies the self reveal message, decrypts it, and saves it for the relevant target.
* **server_accept_recovery_reveal(...)**: Verifies the recovery reveal message, decrypts it, and saves it for the relevant dropped client.
* **server_recover_aggregate(...)**: Performs the final aggregate recovery.

This recovery is two-phased:
* **Phase 1**: Leftover pairwise masks of dropped clients are removed.
* **Phase 2**: Self-masks of survivor clients are removed.

Ultimately, the server only obtains the true aggregate.

* **server_destroy(...)**: Performs server state cleanup.

**5.9 kyber.c / crypto.h**

This file provides the ML-KEM wrapper layer.

**Tasks:**
* public key size
* secret key size
* ciphertext size
* shared secret size
* keypair generation
* encapsulation
* decapsulation

Meaning, it prevents upper layers from dealing directly with liboqs details.

**5.10 dilithium.c / crypto.h**

This file provides the ML-DSA / Dilithium wrapper layer.

**Tasks:**
* public key size
* secret key size
* max signature size
* keypair generation
* sign
* verify

Transport and client-side signature operations rely on this.

# 6. Data structures and state logic

**6.1 secagg_client_round_t**

This struct holds the round state on the client side. Inside, it contains:

* client id
* n_clients
* update_len
* round_id
* its own sign keypair
* its own box/KEM keypair
* peer public key records
* mask state
* self share list
* recovery share list
* state flags.

This struct carries the full context of the client throughout the round.

**6.2 secagg_server_t**

This struct holds the round state on the server side. Inside, it contains:

* how many clients exist
* how many survivors
* how many dropped
* survivor list
* dropped list
* round id
* client public key records
* server's own KEM keypair
* reveal share state for each client
* masked_sum.

**6.3 secagg_encrypted_share_t**

This is the reveal share transport format.

In the new architecture, it has the fields: `kem_ciphertext`, `kem_ciphertext_len`, `nonce`, `ciphertext`, `ciphertext_len`.

This structure ensures the reveal share is transported to the server securely and with its integrity preserved.

# 7. How does the protocol work step-by-step?

This is the most important part here.

**Step 1 — Cryptographic initialization**
At the start of the program: `secagg_crypto_init()` is called. This is required for libsodium initialization.

**Step 2 — Client identities and keypairs**
Each client generates:
* Dilithium sign keypair
* ML-KEM box/KEM keypair

Server also generates:
* its own ML-KEM keypair

**Step 3 — Client round init**
For each client: `client_round_init()` is called. This prepares: round id, keys, update length, mask state.

**Step 4 — Peer public key registrations**
Each client registers the public keys of other clients with `client_round_register_peer_keys()`. Without this, pairwise KEM secret establishment cannot be done.

**Step 5 — Pairwise shared secret establishment**
A one-way rule is used for each client pair:
* lower id party encapsulates
* higher id party accepts

Meaning:
`client_round_make_peer_kem_ciphertext(i, j, ...)`
`client_round_accept_peer_kem_ciphertext(j, i, ...)`

This way, a single shared secret is created for each pair. This shared secret is later used to derive the pairwise mask seed.

**Step 6 — Share generation**
Each client:
* splits its own self seed with Shamir
* splits its recovery secret with Shamir

This operation is done with: `client_round_build_shares()`. As a result: self shares, recovery shares are ready.

**Step 7 — Share distribution**
In a real system, these shares are distributed among clients. In this prototype, the test harness simulates this distribution. Meaning: the share generated by client i for j is placed in the respective slot of client j. This way, during the reveal phase, each client holds the relevant shares.

**Step 8 — Update masking**
The FL side produces an update after local training.

This update is masked with: `client_round_mask_update()`. Inside: self mask is added, pairwise masks are added.

Now the value the server will see is not the real update, but the masked update.

**Step 9 — Masked update message**
The client turns the masked update into a signed message with: `client_round_make_masked_msg()`. When the server receives it, it verifies it with `server_accept_masked_update()` and adds it to the sum.

**Step 10 — Round finalize**
The server knows which clients sent an update. It creates the survivor list and dropped list with `server_finalize_round()`.

**Step 11 — Reveal phase**
Based on the round state, survivor clients send reveal messages:

**Self reveal of survivor clients**
For each survivor target: `client_round_make_self_reveal()` is called. The server accepts them with `server_accept_self_reveal()`.

**Recovery reveal for dropped clients**
For each dropped target: `client_round_make_recovery_reveal()` is called. The server accepts them with `server_accept_recovery_reveal()`.

**Step 12 — Aggregate recovery**
The server calls: `server_recover_aggregate()`.

This function:
* removes leftover pairwise masks of dropped clients
* removes self masks of survivor clients

As a result: only the true aggregate sum remains.

# 8. What do the tests verify? 

This project comes with four main tests.

**8.1 test_shamir**
Verifies: 32 byte secret split/reconstruct, 320 byte recovery secret split/reconstruct, minimum share scenario, below threshold reconstruct rejection. This test shows the secret sharing layer works.

**8.2 test_masks**
Verifies: Do pairwise mask contributions cancel correctly when summed? This is the core test of the masking logic.

**8.3 test_transport**
Verifies: KEM+AEAD encrypt/decrypt roundtrip, tampered AEAD ciphertext reject, tampered KEM ciphertext reject, wrong key reject, Dilithium sign/verify roundtrip, tampered message reject, wrong signer reject. This test shows the transport and signature layer behaves securely.

**8.4 test_full_round**
Verifies: full secure aggregation round, 0 dropout scenario, 3 dropout scenario, below threshold abort, spoofed sender rejection, tampered masked update rejection. This test is the most critical integration test.

# 9. What is important for FL integration?

Since it's important that the person reading this README will be doing FL integration, I write the practical points separately here.

**What the FL side needs to provide to this code**
For each client: local update vector (`float *`), update length, round id.

**Main flow the FL side will call**
Roughly for each client:
* `client_round_init()`
* peer key registrations
* peer-KEM setup
* `client_round_build_shares()`

After local training:
* `client_round_mask_update()`

To send to the server:
* `client_round_make_masked_msg()`

At the end of the round if needed:
* `client_round_make_self_reveal()`
* `client_round_make_recovery_reveal()`

On the server side:
* `server_init()`
* client key registrations
* `server_accept_masked_update()`
* `server_finalize_round()`
* reveal acceptance
* `server_recover_aggregate()`

So the FL side can use this secure aggregation layer in the format of "local update generated → masked and sent to server → aggregate received back".

# 10. Limitations of this prototype

Although this project is a strong working prototype, some points are at the prototype level:

* Test harness simulates some distribution phases
* Real networking layer is minimal here
* Share distribution and peer-KEM exchange should be tied to a real production messaging layer
* Formal security proof is not within the scope of this repo
* This implementation is more suited for research / prototype purposes

Despite this: protocol logic, masking, recovery, transport security, and PQ integration are in a working structure together.